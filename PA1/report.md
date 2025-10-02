# PA1 odd even sort

## source code

```c++
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <mpi.h>

#include "worker.h"

void mergeSort(float * localData, int localDataSize, \
  float * neighbor, int neighborSize, float * result, bool isLeftNeighbor) {
  if(isLeftNeighbor){
    int ii = 0, jj = 0;
    for (int i = 0; i < localDataSize; i++){
      if (jj == neighborSize) {
        result[i] = localData[ii]; ii++;
      }
      else if (ii == localDataSize){
        result[i] = neighbor[jj]; jj++;
      }
      else{
        result[i] = localData[ii] < neighbor[jj] ? localData[ii++] : neighbor[jj++];
      }
    }
  }
  else{
    int ii = localDataSize -1, jj = neighborSize - 1;
    for (int i = localDataSize - 1; i >= 0; i--){
      if (jj == -1){
        result[i] = localData[ii]; ii--;
      }
      else if (ii == -1){
        result[i] = neighbor[jj]; jj--;
      }
      else{
        result[i] = localData[ii] > neighbor[jj] ? localData[ii--] : neighbor[jj--];
      }
    }
  }
}

void Worker::sort() {
  /** Your code ... */
  // you can use variables in class Worker: n, nprocs, rank, block_len, data
  if (out_of_range){
    return;
  }

  // Calculate the size of each blocks
  size_t blockSize = ceiling(n, nprocs);

   // Allocate memory for neighboring data and merged data
  float * neighborData = new float[blockSize];
  float * mergedData = new float[block_len];

  // MPI variables for communication
  MPI_Status status;
  MPI_Request request[2];

  // local sort
  std::sort(data, data + block_len);

  // // Perform odd-even transposition sort
  int iterCount = -1;
  // update iterCount 
  while (++iterCount < nprocs){ 

    // Determine the neighbor process for communication
    int neighbor = ((rank % 2) == (iterCount % 2)) ? (rank + 1) : (rank - 1);
    int neighbor_len;
    // Skip communication if neighbor process is out of range
    if (neighbor < 0 || (neighbor > rank && last_rank)){
      continue;
    }
    
    // Communication: Send data to neighbor and receive data from neighbor
    MPI_Isend(data, block_len, MPI_FLOAT, neighbor, iterCount, MPI_COMM_WORLD, &request[0]);
    MPI_Irecv(neighborData, blockSize, MPI_FLOAT, neighbor, iterCount, MPI_COMM_WORLD, &request[1]);
    MPI_Wait(& request[1], & status);
    MPI_Get_count(& status, MPI_FLOAT, & neighbor_len);


    // Determine if the neighbor data needs to be merged with local data
    bool isLeftNeighbor = rank < neighbor;
    if ((isLeftNeighbor && data[block_len - 1] > neighborData[0]) || (!isLeftNeighbor && neighborData[neighbor_len - 1] > data[0])) {
      // Merge neighbor data with local data
      mergeSort(data, block_len, neighborData, neighbor_len, mergedData, isLeftNeighbor);
      // Swap merged data with local data
      std::swap(data, mergedData);
    }
    MPI_Wait(& request[0], nullptr);
  }

  // Deallocate memory for neighbor data and merged data
  delete[] neighborData;
  delete[] mergedData;
}

```

## 性能优化

1. **局部排序：** 直接调用 `std::sort` 对本地的数据块进行了排序，利用标准库中已经优化好的排序算法提高了排序的效率

   ```c++
   std::sort(data, data + block_len);
   ```

2. **非阻塞通信：** 使用了 MPI 的非阻塞通信机制，例如 `MPI_Isend` 和 `MPI_Irecv`，这允许进程在等待通信完成时可以继续执行其他任务，从而提高了并行性和通信效率。

   ```c++
       // Communication: Send data to neighbor and receive data from neighbor
       MPI_Isend(data, block_len, MPI_FLOAT, neighbor, iterCount, MPI_COMM_WORLD, &request[0]);
       MPI_Irecv(neighborData, blockSize, MPI_FLOAT, neighbor, iterCount, MPI_COMM_WORLD, &request[1]);
   ```

3. **缓冲区：** 在通信过程中，通过为通信操作提供缓冲区来存储发送和接收的数据，从而减少了通信的开销。使用了`data`数组作为发送缓冲区，`neighborData`数组作为接收缓冲区。

4. **动态调度：**  通过迭代地确定与当前进程通信的邻居进程，使用动态调度的方式避免了在每次迭代中都需要进行所有进程之间的通信，从而降低了通信开销。

## 性能测试

| Process ($N\times P$) | Running Time（ms） | 加速比             |
| --------------------- | ------------------ | ------------------ |
| $1×1$                 | 12440.099000       |                    |
| $1×2$                 | 6495.291000        | 1.9152489087863807 |
| $1×4$                 | 3449.068000        | 3.6068001558681937 |
| $1×8$                 | 1919.578000        | 6.480642620409277  |
| $1×16$                | 1160.761000        | 10.717192428070895 |
| $2×16$                | 1148.401000        | 10.832539330773832 |