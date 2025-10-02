# PA2 report

## 实现

利用CUDA对Floyd-Warshall算法进行并行化，解决图中的全对最短路径（APSP）问题。利用GPU的并行处理能力，通过分块并行处理图的不同区域来提高计算效率。

我们的算法实现分为三步，每步分别对应一个kernel。

```c++
        process_diagonal_block<<<blk1, thr>>>(n, phr, graph); //stage 1
        process_border_block<<<blk2, thr>>>(n, phr, graph); // stage 2
        process_off_diagonal_block<<<blk3, thr>>>(n, phr, graph); // stage 3
```

### 主循环

```c++
void apsp(int n, /* device */ int *graph){
    int num_blocks = (n - 1) / BLOCK_SIZE + 1;
    for (int phr = 0; phr < num_blocks; phr++){
        // loop over phases
        dim3 thr(BLOCK_SIZE / THREAD_SIZE, BLOCK_SIZE / THREAD_SIZE);
        dim3 blk1(1, 1);
        dim3 blk2(num_blocks, 2);
        dim3 blk3(num_blocks, num_blocks + 1);

        process_diagonal_block<<<blk1, thr>>>(n, phr, graph); //stage 1
        process_border_block<<<blk2, thr>>>(n, phr, graph); // stage 2
        process_off_diagonal_block<<<blk3, thr>>>(n, phr, graph); // stage 3
    }
}
```

将邻接矩阵划分为大小为每块为$32\times32$的分块矩阵，外循环执行$\lceil \frac{n}{32}\rceil$步，每一步内执行三个阶段，依次处理中心块（只依赖于自己），十字块（依赖于自己和中心块），周围块（依赖于十字块）。由于每个线程块最多能开1024个线程，因此块的大小就设为了$32\times32$，每个线程负责处理分块子矩阵中的一个元素。

第一个stage只需要处理一个子矩阵，因此只用一个grid，对应`grid_stage1`。

第二个stage需要处理$2\lceil \frac{n}{32}\rceil - 1$个子矩阵，因此分配了$2\lceil \frac{n}{32}\rceil$个grid，对应`grid_stage2`，在stage2 kernel内部判断不处理中心块。

第三个stage需要处理$(\lceil \frac{n}{32}\rceil-1)^2$个子矩阵，因此分配了$\lceil \frac{n}{32}\rceil^2$个grid，对应`grid_stage2`，在stage3 kernel内部判断不处理中心块和十字块。

### process diagonal blocks

```c++
// process the diagonal blocks
__global__ void process_diagonal_block(int n, int phr, int *graph){
    __shared__ int res[SM_SIZE];

    // thread indices within the block
    int thr_x = THREAD_SIZE * threadIdx.x;
    int thr_y = THREAD_SIZE * threadIdx.y;

    int res_id_1 = thr_y * BLOCK_SIZE + thr_x; // indices for the 2x2 submatrix handled by this thread
    int res_id_2 = thr_y * BLOCK_SIZE + thr_x + 1;
    int res_id_3 = (thr_y + 1) * BLOCK_SIZE + thr_x;
    int res_id_4 = (thr_y + 1) * BLOCK_SIZE + thr_x + 1;

    // absoulte indices
    int abs_x, abs_y, id_abs_1, id_abs_2, id_abs_3, id_abs_4;
    abs_x = phr * BLOCK_SIZE + thr_x;
    abs_y = phr * BLOCK_SIZE + thr_y;
    id_abs_1 = abs_y * n + abs_x;
    id_abs_2 = abs_y * n + abs_x + 1;
    id_abs_3 = (abs_y + 1) * n + abs_x;
    id_abs_4 = (abs_y + 1) * n + abs_x + 1;

    // get the lengths of the 2x2 submatrix
    int length_1, length_2, length_3, length_4;
    res[res_id_1] = length_1 = (abs_x < n && abs_y < n) ? graph[id_abs_1] : MAX_LEN;
    res[res_id_2] = length_2 = (abs_x + 1 < n && abs_y < n) ? graph[id_abs_2] : MAX_LEN;
    res[res_id_3] = length_3 = (abs_x < n && abs_y + 1 < n) ? graph[id_abs_3] : MAX_LEN;
    res[res_id_4] = length_4 = (abs_x + 1 < n && abs_y + 1 < n) ? graph[id_abs_4] : MAX_LEN;

    __syncthreads();  // wait for all threads to finish

    // // Perform the Floyd-Warshall algorithm on the shared memory block
    for (int k = 0; k < BLOCK_SIZE; k++){
        int yk1 = res[thr_y * BLOCK_SIZE + k];
        int yk2 = res[(thr_y + 1) * BLOCK_SIZE + k];
        int xk1 = res[k * BLOCK_SIZE + thr_x];
        int xk2 = res[k * BLOCK_SIZE + thr_x + 1];
        length_1 = min(length_1, yk1 + xk1);
        length_2 = min(length_2, yk1 + xk2);
        length_3 = min(length_3, yk2 + xk1);
        length_4 = min(length_4, yk2 + xk2);
        __syncthreads();
        res[res_id_1] = length_1;
        res[res_id_2] = length_2;
        res[res_id_3] = length_3;
        res[res_id_4] = length_4;
        __syncthreads();
    }

    // update the graph with the new lengths
    if (abs_x + 1 < n){
        if (abs_y + 1 < n){
            graph[id_abs_1] = length_1;
            graph[id_abs_2] = length_2;
            graph[id_abs_3] = length_3;
            graph[id_abs_4] = length_4;
        }
      else if (abs_y < n){
            graph[id_abs_1] = length_1;
            graph[id_abs_2] = length_2;
        }
    }
  else if (abs_x < n){
        if (abs_y + 1 < n){
            graph[id_abs_1] = length_1;
            graph[id_abs_3] = length_3;
        }
      else if (abs_y < n){
            graph[id_abs_1] = length_1;
        }
    }
}
```

* 该函数的功能是并行处理图的对角块。在中心块内部执行Floyd-Warshall算法，数据依赖仅是这个块本身，因此可以将这个块整体缓存到shared memory中，块内的之后所有访问就能加速很多。利用共享内存存储中间结果，以实现高效的内存访问。

* 每个线程处理一个2x2子矩阵，线程以2D网格方式组织。

* 计算最短路径后，更新global memory.

process border block

```c++
// Process the blocks in the same row and column as the diagonal block
__global__ void process_border_block(int n, int phr, int *graph){
    if (blockIdx.x == phr) return;
    
    __shared__ int res[SM_SIZE];  // shared memory for the current block
    __shared__ int pivot[SM_SIZE]; // shared memory for the center block
    
    int thr_x = THREAD_SIZE * threadIdx.x;
    int thr_y = THREAD_SIZE * threadIdx.y;

    // // Compute indices for the 2x2 submatrix handled by this thread
    int res_id_1 = thr_y * BLOCK_SIZE + thr_x;
    int res_id_2 = thr_y * BLOCK_SIZE + thr_x + 1;
    int res_id_3 = (thr_y + 1) * BLOCK_SIZE + thr_x;
    int res_id_4 = (thr_y + 1) * BLOCK_SIZE + thr_x + 1;

    // get center block
    int pivot_x = phr * BLOCK_SIZE + thr_x;
    int pivot_y = phr * BLOCK_SIZE + thr_y;
    int pivot_id_1 = pivot_y * n + pivot_x;
    int pivot_id_2 = pivot_y * n + pivot_x + 1;
    int pivot_id_3 = (pivot_y + 1) * n + pivot_x;
    int pivot_id_4 = (pivot_y + 1) * n + pivot_x + 1;

    // load center block into shared memory
    pivot[res_id_1] = (pivot_x < n && pivot_y < n) ? graph[pivot_id_1] : MAX_LEN;
    pivot[res_id_2] = (pivot_x + 1 < n && pivot_y < n) ? graph[pivot_id_2] : MAX_LEN;
    pivot[res_id_3] = (pivot_x < n && pivot_y + 1 < n) ? graph[pivot_id_3] : MAX_LEN;
    pivot[res_id_4] = (pivot_x + 1 < n && pivot_y + 1 < n) ? graph[pivot_id_4] : MAX_LEN;

    // get own block coordinates
    int abs_x, abs_y;
    if (blockIdx.y){
        abs_x = blockIdx.x * BLOCK_SIZE + thr_x;
        abs_y = phr * BLOCK_SIZE + thr_y;
    } else {
        abs_x = phr * BLOCK_SIZE + thr_x;
        abs_y = blockIdx.x * BLOCK_SIZE + thr_y;
    }

     // Compute absolute indices in the graph for the current thread
    int id_abs_1 = abs_y * n + abs_x;
    int id_abs_2 = abs_y * n + abs_x + 1;
    int id_abs_3 = (abs_y + 1) * n + abs_x;
    int id_abs_4 = (abs_y + 1) * n + abs_x + 1;
    // Load the current block into shared memory
    int length_1, length_2, length_3, length_4;
    res[res_id_1] = length_1 = (abs_x < n && abs_y < n) ? graph[id_abs_1] : MAX_LEN;
    res[res_id_2] = length_2 = (abs_x + 1 < n && abs_y < n) ? graph[id_abs_2] : MAX_LEN;
    res[res_id_3] = length_3 = (abs_x < n && abs_y + 1 < n) ? graph[id_abs_3] : MAX_LEN;
    res[res_id_4] = length_4 = (abs_x + 1 < n && abs_y + 1 < n) ? graph[id_abs_4] : MAX_LEN;
    __syncthreads();

    // update distances
    if (blockIdx.y){
        for (int k = 0; k < BLOCK_SIZE; k++){
            int path_1 = pivot[thr_y * BLOCK_SIZE + k] + res[k * BLOCK_SIZE + thr_x];
            int path_2 = pivot[thr_y * BLOCK_SIZE + k] + res[k * BLOCK_SIZE + thr_x + 1];
            int path_3 = pivot[(thr_y + 1) * BLOCK_SIZE + k] + res[k * BLOCK_SIZE + thr_x];
            int path_4 = pivot[(thr_y + 1) * BLOCK_SIZE + k] + res[k * BLOCK_SIZE + thr_x + 1];
            length_1 = min(length_1, path_1);
            length_2 = min(length_2, path_2);
            length_3 = min(length_3, path_3);
            length_4 = min(length_4, path_4);
            __syncthreads();
            res[res_id_1] = length_1;
            res[res_id_2] = length_2;
            res[res_id_3] = length_3;
            res[res_id_4] = length_4;
            __syncthreads();
        }
    } 
    else{ // column block
        for (int k = 0; k < BLOCK_SIZE; k++){
            int path_1 = res[thr_y * BLOCK_SIZE + k] + pivot[k * BLOCK_SIZE + thr_x];
            int path_2 = res[thr_y * BLOCK_SIZE + k] + pivot[k * BLOCK_SIZE + thr_x + 1];
            int path_3 = res[(thr_y + 1) * BLOCK_SIZE + k] + pivot[k * BLOCK_SIZE + thr_x];
            int path_4 = res[(thr_y + 1) * BLOCK_SIZE + k] + pivot[k * BLOCK_SIZE + thr_x + 1];
            length_1 = min(length_1, path_1);
            length_2 = min(length_2, path_2);
            length_3 = min(length_3, path_3);
            length_4 = min(length_4, path_4);
            __syncthreads();
            res[res_id_1] = length_1;
            res[res_id_2] = length_2;
            res[res_id_3] = length_3;
            res[res_id_4] = length_4;
            __syncthreads();
        }
    }
    // write the results back to global memory
    if (abs_x + 1 < n){
        if (abs_y + 1 < n){
            graph[id_abs_1] = length_1;
            graph[id_abs_2] = length_2;
            graph[id_abs_3] = length_3;
            graph[id_abs_4] = length_4;
        } else if (abs_y < n){
            graph[id_abs_1] = length_1;
            graph[id_abs_2] = length_2;
        }
    }
    else if (abs_x < n){
        if (abs_y + 1 < n){
            graph[id_abs_1] = length_1;
            graph[id_abs_3] = length_3;
        } else if (abs_y < n){
            graph[id_abs_1] = length_1;
        }
    }
}

```

* 该函数的功能是处理与对角块相同行和列中的块。在十字块执行Floyd-Warshall算法，数据依赖是中心块和十字块自己，因此需要cache的块有两个，一个是center block,一个是当前正在处理的block。

* 每个线程负责处理块内的2x2子矩阵，块以2D网格方式组织。

* 最后等待计算完成算完之后，更新global memory中的通过中心块的距离。

### Stage 3

```c++
// the remaining blocks
__global__ void process_off_diagonal_block(int n, int phr, int *graph){
    if (blockIdx.x == phr || blockIdx.y == phr) return;
    
    __shared__ int vertical[SM_SIZE];
    __shared__ int horizontal[SM_SIZE];
    // Thread indices within the block
    int thr_x = THREAD_SIZE * threadIdx.x;
    int thr_y = THREAD_SIZE * threadIdx.y;

    // compute indices for the 2x2 submatrix handled by this thread
    int res_id_1 = thr_y * BLOCK_SIZE + thr_x;
    int res_id_2 = thr_y * BLOCK_SIZE + thr_x + 1;
    int res_id_3 = (thr_y + 1) * BLOCK_SIZE + thr_x;
    int res_id_4 = (thr_y + 1) * BLOCK_SIZE + thr_x + 1;

    // get horizontal block
    int hor_x = phr * BLOCK_SIZE + thr_x;
    int hor_y = blockIdx.y * BLOCK_SIZE + thr_y;
    int hor_id1 = hor_y * n + hor_x;
    int hor_id2 = hor_y * n + hor_x + 1;
    int hor_id3 = (hor_y + 1) * n + hor_x;
    int hor_id4 = (hor_y + 1) * n + hor_x + 1;

    // coordinates for the horizontal and vertical blocks
    horizontal[res_id_1] = (hor_x < n && hor_y < n) ? graph[hor_id1] : MAX_LEN;
    horizontal[res_id_2] = (hor_x + 1 < n && hor_y < n) ? graph[hor_id2] : MAX_LEN;
    horizontal[res_id_3] = (hor_x < n && hor_y + 1 < n) ? graph[hor_id3] : MAX_LEN;
    horizontal[res_id_4] = (hor_x + 1 < n && hor_y + 1 < n) ? graph[hor_id4] : MAX_LEN;

    // compute coordinates for vertical block
    int ver_x = blockIdx.x * BLOCK_SIZE + thr_x;
    int ver_y = phr * BLOCK_SIZE + thr_y;
    int ver_id1 = ver_y * n + ver_x;
    int ver_id2 = ver_y * n + ver_x + 1;
    int ver_id3 = (ver_y + 1) * n + ver_x;
    int ver_id4 = (ver_y + 1) * n + ver_x + 1;

    // load the horizontal block into shared memory
    vertical[res_id_1] = (ver_x < n && ver_y < n) ? graph[ver_id1] : MAX_LEN;
    vertical[res_id_2] = (ver_x + 1 < n && ver_y < n) ? graph[ver_id2] : MAX_LEN;
    vertical[res_id_3] = (ver_x < n && ver_y + 1 < n) ? graph[ver_id3] : MAX_LEN;
    vertical[res_id_4] = (ver_x + 1 < n && ver_y + 1 < n) ? graph[ver_id4] : MAX_LEN;

    // compute absolute indices in the graph for the vertical block
    int abs_x = blockIdx.x * BLOCK_SIZE + thr_x;
    int abs_y = blockIdx.y * BLOCK_SIZE + thr_y;
    int id_abs_1 = abs_y * n + abs_x;
    int id_abs_2 = abs_y * n + abs_x + 1;
    int id_abs_3 = (abs_y + 1) * n + abs_x;
    int id_abs_4 = (abs_y + 1) * n + abs_x + 1;

    // load into memory
    int length_1, length_2, length_3, length_4;
    length_1 = (abs_x < n && abs_y < n) ? graph[id_abs_1] : MAX_LEN;
    length_2 = (abs_x + 1 < n && abs_y < n) ? graph[id_abs_2] : MAX_LEN;
    length_3 = (abs_x < n && abs_y + 1 < n) ? graph[id_abs_3] : MAX_LEN;
    length_4 = (abs_x + 1 < n && abs_y + 1 < n) ? graph[id_abs_4] : MAX_LEN;

    __syncthreads();

    // update distances using the vertical and horizontal blocks
    for (int k = 0; k < BLOCK_SIZE; k++){
        int path_1, path_2, path_3, path_4;
        path_1 = horizontal[thr_y * BLOCK_SIZE + k] + vertical[k * BLOCK_SIZE + thr_x];
        path_2 = horizontal[thr_y * BLOCK_SIZE + k] + vertical[k * BLOCK_SIZE + thr_x + 1];
        path_3 = horizontal[(thr_y + 1) * BLOCK_SIZE + k] + vertical[k * BLOCK_SIZE + thr_x];
        path_4 = horizontal[(thr_y + 1) * BLOCK_SIZE + k] + vertical[k * BLOCK_SIZE + thr_x + 1];
        
        length_1 = min(length_1, path_1);
        length_2 = min(length_2, path_2);
        length_3 = min(length_3, path_3);
        length_4 = min(length_4, path_4);
    }
    
    if (abs_x + 1 < n){
        if (abs_y + 1 < n){
            graph[id_abs_1] = length_1;
            graph[id_abs_2] = length_2;
            graph[id_abs_3] = length_3;
            graph[id_abs_4] = length_4;
        } 
        else if (abs_y < n){
            graph[id_abs_1] = length_1;
            graph[id_abs_2] = length_2;
        }
    }
    else if (abs_x < n){
        if (abs_y + 1 < n){
            graph[id_abs_1] = length_1;
            graph[id_abs_3] = length_3;
        } 
        else if (abs_y < n){
            graph[id_abs_1] = length_1;
        }
    }

}

}
```

* 处理剩余的非对角块。功能是在周围块执行Floyd-Warshall算法，数据依赖是周围块对应的纵横两个十字块，因此需要同时cache水平和垂直块。

* 使用循环展开进行FW算法，每个线程处理块内的2x2子矩阵，块以2D网格方式组织。最后更新通过水平和垂直块的路径距离，写回global memory。

## 测试结果

| n      | 1000  | 2500   | 5000    | 7500     | 10000    |
| ------ | ----- | ------ | ------- | -------- | -------- |
| ref    | 14.78 | 378.15 | 2972.42 | 10018.11 | 22613.50 |
| ours   | 1.84  | 13.87  | 84.94   | 284.33   | 638.35   |
| 加速比 | 8.03x | 27.25x | 35.02x  | 35.21x   | 35.42x   |

