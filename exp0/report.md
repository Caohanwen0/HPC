# Report

### code

```c++
// openmp_pow.cpp
void pow_a(int *a, int *b, int n, int m) {
    // TODO: 使用 omp parallel for 并行这个循环
    #pragma omp parallel for
    for (int tid = 0; tid < omp_get_num_threads(); tid ++ ){
        int scale = n / omp_get_num_threads(); // 每个线程处理的数据量
        int start_i = omp_get_thread_num() * scale; // 每个线程处理的起始位置
        for (int i = start_i; i < start_i + scale; i++) {
            int x = 1;
            for (int j = 0; j < m; j++)
                x *= a[i];
            b[i] = x;
        }
    }
}
```

```c++
// mpi_pow.cpp
void pow_a(int *a, int *b, int n, int m, int comm_sz /* 总进程数 */) {
    // TODO: 对这个进程拥有的数据计算 b[i] = a[i]^m
    // mpi_pow.cpp
    for (int i = 0; i < n / comm_sz; i++) {
        int x = 1;
        for (int j = 0; j < m; j++)
            x *= a[i];
        b[i] = x;
    }
}
```

 ### openmp result

![Screen Shot 2024-03-19 at 09.25.57](../../../../../Library/Application%20Support/typora-user-images/Screen%20Shot%202024-03-19%20at%2009.25.57.png)



|           | 1        | 7        | 14        | 28        |
| --------- | -------- | -------- | --------- | --------- |
| 时间 / us | 14009880 | 2012628  | 1013490   | 501746    |
| 加速比    |          | 6.960988 | 13.823402 | 27.922255 |

![Screen Shot 2024-03-19 at 09.26.15](../../../../../Library/Application%20Support/typora-user-images/Screen%20Shot%202024-03-19%20at%2009.26.15.png)

| 线程   | 1×1      | 1×7      | 1×14      | 1×28      | 2×28      |
| ------ | -------- | -------- | --------- | --------- | --------- |
| 时间   | 14009880 | 2012628  | 1013490   | 501746    | 360642    |
| 加速比 |          | 6.960988 | 13.823402 | 27.922255 | 38.847056 |