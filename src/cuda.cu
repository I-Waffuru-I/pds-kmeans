#include "CSVWriter.hpp"
#include "centroids.hpp"
#include "helpers.hpp"
#include "rng.h"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <vector>

namespace fs = std::filesystem;

// insane macro online gevonden
#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t e_ = (call);                                                   \
    if (e_ != cudaSuccess) {                                                   \
      std::cerr << "CUDA error: " << cudaGetErrorString(e_) << " at "          \
                << __FILE__ << ":" << __LINE__ << std::endl;                   \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

// void naiveClustering(std::vector<double> &centroids,
//                      std::vector<double> &allData, std::vector<int> &cPoints,
//                      double &avgDist, DataSize &size, bool &changed)

__global__ void assignPtsToCentroids(const double *data,
                                     const double *centroids,
                                     int *pointInCentroid, double *sums,
                                     int *counts, size_t rows, size_t cols,
                                     size_t k, bool *changed, const int *done) {

  size_t repId = blockIdx.y;
  // is safe vgm? want heel de block returned, dus geen deadlocks ofzo
  if (done[repId])
    return;

  // slice pointers naar deze rep
  centroids += repId * k * cols;
  pointInCentroid += repId * rows;
  sums += repId * k * cols;
  counts += repId * k;

  extern __shared__ double smem[];
  double *sCentroids = smem;                // k*cols
  double *sSums = sCentroids + k * cols;    // k*cols
  int *sCounts = (int *)(sSums + k * cols); // k

  // init
  for (size_t i = threadIdx.x; i < k * cols; i += blockDim.x) {
    sCentroids[i] = centroids[i];
    sSums[i] = 0.0;
  }
  for (size_t i = threadIdx.x; i < k; i += blockDim.x)
    sCounts[i] = 0;

  __syncthreads();

  // being pixel p
  // find closest cluster
  // check if this can be sped up through coalescent MA
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < rows;
       idx += stride) { // moet tot syncthreads hieronder geraken
    int bestK = 0;
    double minDist = DBL_MAX;
    for (size_t j = 0; j < k; j++) {
      double d = 0;
      // TODO idx & idy gebruiken ipv forloop
      for (size_t c = 0; c < cols; c++) {
        double diff = data[idx * cols + c] - sCentroids[j * cols + c];
        d += diff * diff;
      }
      if (d < minDist) {
        minDist = d;
        bestK = (int)j;
      }
    }

    if (pointInCentroid[idx] != bestK) {
      pointInCentroid[idx] = bestK;
      // data race boeit nie want t'is toch ma T/F
      changed[repId] = true;
    }

    for (size_t c = 0; c < cols; c++) {
      atomicAdd(&sSums[(size_t)bestK * cols + c], data[idx * cols + c]);
    }
    atomicAdd(&sCounts[bestK], 1);
  } // einde calc

  __syncthreads();

  // mergen van results
  for (size_t i = threadIdx.x; i < k * cols; i += blockDim.x)
    atomicAdd(&sums[i], sSums[i]);
  for (size_t i = threadIdx.x; i < k; i += blockDim.x)
    atomicAdd(&counts[i], sCounts[i]);
}

__global__ void updateCentroids(double *centroids, double *sums, int *counts,
                                bool *changed, int *done, int *steps,
                                size_t cols, size_t k) {
  size_t repId = blockIdx.x;
  if (done[repId])
    return;

  // elke thread is een k hier
  size_t idx = threadIdx.x;
  if (idx >= k)
    return;

  centroids += repId * k * cols;
  sums += repId * k * cols;
  counts += repId * k;

  if (counts[idx] > 0) {
    for (size_t c = 0; c < cols; c++) {
      centroids[idx * cols + c] = sums[idx * cols + c] / counts[idx];
    }
  }
  // reset voor volgende step
  for (size_t c = 0; c < cols; c++) {
    sums[idx * cols + c] = 0;
  }
  counts[idx] = 0;

  if (idx == 0) {
    steps[repId]++;
    if (!changed[repId])
      done[repId] = 1;
    changed[repId] = false;
  }
}

// CLEAN
/* https://thrust.readthedocs.io/en/latest/group__transformed__reductions_gaba339b23d412c93369720f2df77914ed.html
struct absolute_value : public unary_function<T,T> {
  __host__ __device__ T operator()(const T &x) const
  {
    return x < T(0) ? -x : x;
  }
};
...
int data[6] = {-1, 0, -2, -2, 1, -3};
int result = thrust::transform_reduce(thrust::host,
                                      data, data + 6,
                                      absolute_value<int>(),
                                      0,
                                      thrust::maximum<int>());
*/
// blockIdx.y = repetition; total[rep] receives that repetition's sum.
// Needs a block size that is a multiple of 32 (launched with 256).
__global__ void sumSquaredDist(const double *data, const double *centroids,
                               const int *assign, double *total, size_t rows,
                               size_t cols, size_t k) {
  size_t repId = blockIdx.y;
  centroids += repId * k * cols;
  assign += repId * rows;

  double local = 0.0;
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  for (size_t i = idx; i < rows; i += (size_t)gridDim.x * blockDim.x) {
    const double *c = &centroids[(size_t)assign[i] * cols];
    for (size_t j = 0; j < cols; j++) {
      double d = data[i * cols + j] - c[j];
      local += d * d;
    }
  }

  // crazy wizardry gevonden in een public repo
  // fixen van bitshift operations is ook wat geholpen door ai want daar zijn we
  // niet ervaren genoeg voor.
  // Met 32 t in een warp laat ge threads 1-16 hun
  // value updaten met die van 17-32 dan 1-8 die van 9-16, etc tot ge de som
  // hebt
  for (int off = 16; off > 0; off >>= 1)
    local += __shfl_down_sync(0xffffffff, local, off);

  // one value per warp set into shared memory and then reduced by first warp
  __shared__ double warpSum[32];
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  // laat lane 0 de som schrijven van die zen warp
  if (lane == 0)
    warpSum[warp] = local;
  __syncthreads();

  if (warp == 0) {
    int nWarps = (blockDim.x + 31) / 32;
    local = (lane < nWarps) ? warpSum[lane] : 0.0;
    // opnieuw, tel de sums van elke warp op met die crazy trick
    for (int off = 16; off > 0; off >>= 1)
      local += __shfl_down_sync(0xffffffff, local, off);
    if (lane == 0)
      atomicAdd(&total[repId], local);
  }
}

// CLEAN
// tmp werken met serial stuk om te checken of de eerste kernel werkt
void tmpUpdateCentroids(const double *data, double *centroids,
                        const double *pointInCentroid, size_t rows, size_t cols,
                        size_t k) {
  std::vector<double> cpoints(k * cols, 0.0);
  std::vector<size_t> cpointCount(k, 0);
  for (size_t p = 0; p < rows; p++) {
    double cId = pointInCentroid[p];
    cpointCount[cId]++;
    // sum up
    for (size_t c = 0; c < cols; c++) { // omg c++ namedropped
      cpoints[cId * cols + c] += data[p * cols + c];
    }
  }

  // calc averages and update
  for (size_t j = 0; j < k; j++) {
    if (cpointCount[j] == 0)
      continue; // keep centroid as is

    // t
    for (size_t c = 0; c < cols; c++) { // omggg again!
      centroids[j * cols + c] = cpoints[j * cols + c] / cpointCount[j];
    }
  }
}

int kmeansCUDA(Rng &rng, const std::string &inputFile,
               const std::string &outputFileName, int numClusters,
               int repetitions, int numBlocks, int numThreads,
               const std::string &centroidDebugFileName,
               const std::string &clusterDebugFileName) {

  int dev = 0;
  {
    int devCount = 0;
    cudaError_t e = cudaGetDeviceCount(&devCount);
    if (e != cudaSuccess || devCount < 1) {
      std::cerr << "No CUDA device found!" << std::endl;
      exit(1);
    }
    CUDA_CHECK(cudaGetDevice(&dev));
  }
  // If debug filenames are specified, this opens them. The is_open method
  // can be used to check if they are actually open and should be written to.
  FileCSVWriter centroidDebugFile = openDebugFile(centroidDebugFileName);
  FileCSVWriter clustersDebugFile = openDebugFile(clusterDebugFileName);

  fs::path dirPath;
  try {
    dirPath = fs::path(outputFileName).parent_path();
    if (fs::create_directories(dirPath)) {
      std::cout << "Created new directory" << std::endl;
    } else {
      std::cout << "Directory already exists" << std::endl;
    }
  } catch (std::exception &e) {
    std::cout << e.what() << std::endl;
  }

  FileCSVWriter csvOutputFile(outputFileName);
  if (!csvOutputFile.is_open()) {
    std::cerr << "Unable to open output file " << outputFileName << std::endl;
    return -1;
  }

  std::ifstream datasetFile;
  datasetFile.open(inputFile);
  if (!datasetFile.is_open()) {
    std::cerr << "Unable to open input file " << inputFile << std::endl;
    return -1;
  }

  std::vector<double> allData;
  DataSize datafmt = readData(datasetFile, allData);
  const size_t rows = datafmt.rows, cols = datafmt.cols, k = numClusters;

  double bestDistSquaredSum =
      std::numeric_limits<double>::max(); // can only get better
  std::vector<int> bestCluster(rows);
  // to save the number of steps each rep needed
  std::vector<size_t> stepsPerRepetition(repetitions);
  // trace van repetition 0 (centroids + assignments)
  std::vector<double> centroids(k * cols);
  std::vector<int> pointsCentroid(rows);

  int threads = (numThreads > 1 && numThreads <= 1024) ? numThreads : 256;
  int blocks =
      (numBlocks > 0) ? numBlocks : (int)((rows + threads - 1) / threads);

  size_t sharedMem = (2 * k * cols) * sizeof(double) + k * sizeof(int);
  {
    int maxShared = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&maxShared,
                                      cudaDevAttrMaxSharedMemoryPerBlock, dev));
    if (sharedMem > (size_t)maxShared) {
      std::cerr << "k*cols too large for shared memory (" << sharedMem << " > "
                << maxShared << " bytes)" << std::endl;
      return -1;
    }
  }
  int numSMs = 0;
  CUDA_CHECK(
      cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));

  double *pdata;
  CUDA_CHECK(cudaMalloc(&pdata, rows * cols * sizeof(double)));
  CUDA_CHECK(cudaMemcpy(pdata, allData.data(), rows * cols * sizeof(double),
                        cudaMemcpyHostToDevice));

  size_t perRepBytes =
      rows * sizeof(int) + 2 * k * cols * sizeof(double) + k * sizeof(int) + 64;
  size_t freeB = 0;
  size_t totalB = 0;
  CUDA_CHECK(cudaMemGetInfo(&freeB, &totalB));
  size_t batch = std::max<size_t>(1, (size_t)(freeB * 0.8) / perRepBytes);
  if (const char *env = std::getenv("KMEANS_REP_BATCH")) {
    long v = std::strtol(env, nullptr, 10);
    if (v >= 1)
      batch = (size_t)v;
  }
  batch = std::min<size_t>({batch, (size_t)repetitions, 65535});
  std::cerr << "# repetitions per batch: " << batch << std::endl;

  double *pcentroids, *psums, *psqDist;
  int *pPointToCentroid, *pcounts, *pdone, *psteps;
  bool *pchanged;
  CUDA_CHECK(cudaMalloc(&pPointToCentroid, batch * rows * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&pcentroids, batch * k * cols * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&psums, batch * k * cols * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&pcounts, batch * k * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&pchanged, batch * sizeof(bool)));
  CUDA_CHECK(cudaMalloc(&pdone, batch * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&psteps, batch * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&psqDist, batch * sizeof(double)));

  std::vector<double> allCentroids(batch * k * cols);
  std::vector<int> hostDone(batch), hostSteps(batch);
  std::vector<double> hostDist(batch);

  // dient als timer
  cudaEvent_t startAllEvt, stopAllEvt;
  CUDA_CHECK(cudaEventCreate(&startAllEvt));
  CUDA_CHECK(cudaEventCreate(&stopAllEvt));

  CUDA_CHECK(cudaEventRecord(startAllEvt));

  for (int rStart = 0; rStart < repetitions; rStart += (int)batch) {
    size_t B = std::min<size_t>(batch, repetitions - rStart);

    // start anew & push to gpu: alle centroids van de batch in volgorde
    // initialiseren, zodat rng dezelfde reeks geeft als in serial 
    for (size_t s = 0; s < B; s++) {
      initCentroids(rng, centroids, allData, datafmt);
      std::copy(centroids.begin(), centroids.end(),
                allCentroids.begin() + s * k * cols);
      if (rStart == 0 && s == 0)
        centroidDebugFile.write(centroids, cols);
    }
    CUDA_CHECK(cudaMemcpy(pcentroids, allCentroids.data(),
                          B * k * cols * sizeof(double),
                          cudaMemcpyHostToDevice));
    // default naar -1 in hex
    CUDA_CHECK(cudaMemset(pPointToCentroid, 0xFF, B * rows * sizeof(int)));
    CUDA_CHECK(cudaMemset(psums, 0, B * k * cols * sizeof(double)));
    CUDA_CHECK(cudaMemset(pcounts, 0, B * k * sizeof(int)));
    CUDA_CHECK(cudaMemset(pchanged, 0, B * sizeof(bool)));
    CUDA_CHECK(cudaMemset(pdone, 0, B * sizeof(int)));
    CUDA_CHECK(cudaMemset(psteps, 0, B * sizeof(int)));

    // trace enkel voor repetition 0
    bool traceSlot0 = (rStart == 0) && (centroidDebugFile.is_open() ||
                                        clustersDebugFile.is_open());

    bool allDone = false;
    do {
      dim3 grid(blocks, (unsigned)B);
      assignPtsToCentroids<<<grid, threads, sharedMem>>>(
          pdata, pcentroids, pPointToCentroid, psums, pcounts, rows, cols, k,
          pchanged, pdone);
      updateCentroids<<<(unsigned)B, (unsigned)k>>>(
          pcentroids, psums, pcounts, pchanged, pdone, psteps, cols, k);
      CUDA_CHECK(cudaGetLastError());

      CUDA_CHECK(cudaMemcpy(hostDone.data(), pdone, B * sizeof(int),
                            cudaMemcpyDeviceToHost));

      if (traceSlot0) {
        if (centroidDebugFile.is_open()) {
          CUDA_CHECK(cudaMemcpy(centroids.data(), pcentroids,
                                k * cols * sizeof(double),
                                cudaMemcpyDeviceToHost));
          centroidDebugFile.write(centroids, cols);
        }
        if (clustersDebugFile.is_open()) {
          CUDA_CHECK(cudaMemcpy(pointsCentroid.data(), pPointToCentroid,
                                rows * sizeof(int), cudaMemcpyDeviceToHost));
          clustersDebugFile.write(pointsCentroid, rows);
        }
        if (hostDone[0]) // laatste pass van repetition 0 is nu gelogd
          traceSlot0 = false;
      }

      allDone = std::all_of(hostDone.begin(), hostDone.begin() + B,
                            [](int d) { return d != 0; });
    } while (!allDone); // end while changed

    // sum of squared distances per repetition, one launch for the whole batch
    int sqThreads = 256; // multiple of 32 (warp reduction)
    int sqBlocks = (int)std::min<size_t>((rows + sqThreads - 1) / sqThreads,
                                         (size_t)numSMs * 8);
    CUDA_CHECK(cudaMemset(psqDist, 0, B * sizeof(double)));
    dim3 sqGrid(sqBlocks, (unsigned)B);
    sumSquaredDist<<<sqGrid, sqThreads>>>(pdata, pcentroids, pPointToCentroid,
                                          psqDist, rows, cols, k);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(hostDist.data(), psqDist, B * sizeof(double),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hostSteps.data(), psteps, B * sizeof(int),
                          cudaMemcpyDeviceToHost));

    // beste repetition bijhouden, in volgorde (strikt < zoals voorheen)
    for (size_t s = 0; s < B; s++) {
      if (hostDist[s] < bestDistSquaredSum) {
        bestDistSquaredSum = hostDist[s];
        CUDA_CHECK(cudaMemcpy(bestCluster.data(), pPointToCentroid + s * rows,
                              rows * sizeof(int), cudaMemcpyDeviceToHost));
      }
      std::cerr << "steps this rep: " << hostSteps[s] << std::endl;
      stepsPerRepetition[rStart + s] = hostSteps[s];
    }

    // Make sure debug logging is only done on the first repetition
    centroidDebugFile.close();
    clustersDebugFile.close();

  } // end reps

  CUDA_CHECK(cudaEventRecord(stopAllEvt));
  CUDA_CHECK(cudaEventSynchronize(stopAllEvt));

  float elapsed;
  CUDA_CHECK(cudaEventElapsedTime(&elapsed, startAllEvt, stopAllEvt));
  std::cerr << "# "
               "Type,blocks,threads,file,seed,clusters,repetitions,"
               "bestdistsquared,timeinseconds"
            << std::endl;
  // blocks = blocks per repetition (total launched = blocks * batch)
  std::cout << "cuda" << "," << blocks << "," << threads << "," << inputFile
            << "," << rng.getUsedSeed() << "," << numClusters << ","
            << repetitions << "," << bestDistSquaredSum << "," << elapsed / 1000
            << std::endl;

  // Write the number of steps per repetition, kind of a signature of the work
  // involved
  csvOutputFile.write(stepsPerRepetition, "# Steps: ");
  // Write best clusters to csvOutputFile, something like
  csvOutputFile.write(bestCluster);

  cudaFree(pPointToCentroid);
  cudaFree(pcentroids);
  cudaFree(pdata);
  cudaFree(psums);
  cudaFree(pcounts);
  cudaFree(pchanged);
  cudaFree(pdone);
  cudaFree(psteps);
  cudaFree(psqDist);
  cudaEventDestroy(startAllEvt);
  cudaEventDestroy(stopAllEvt);

  return 0;
}
