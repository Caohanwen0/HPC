# exp2

## 代码

```c++
void Ring_Allreduce(void* sendbuf, void* recvbuf, int n, MPI_Comm comm, int comm_sz, int my_rank)
{
    // TODO
    // Implement the ring allreduce algorithm

    memcpy(recvbuf, sendbuf, n * sizeof(float));

    int block_size = n / comm_sz; // the block size for each process
    float * recv_data = new float[block_size];
    float * data_buf = (float*)recvbuf;

    MPI_Request request[2];

    for (int i = 0; i < comm_sz - 1; i++){
        int send_offset = ((my_rank + comm_sz - i) % comm_sz) * block_size;
        int recv_offset = ((my_rank + comm_sz - i - 1) % comm_sz) * block_size;
        // send data block
        MPI_Isend(data_buf + send_offset, block_size, MPI_FLOAT, \
            (my_rank + comm_sz + 1) % comm_sz, i, MPI_COMM_WORLD, &request[0]);
        MPI_Irecv(recv_data, block_size, MPI_FLOAT, \
            (my_rank + comm_sz - 1) % comm_sz, i, MPI_COMM_WORLD, &request[1]);
        MPI_Wait(&request[1], nullptr);

        for (int j = 0; j < block_size; j++){
            // add up the received data and local data
            data_buf[recv_offset + j] += recv_data[j];
        }

        MPI_Wait(&request[0], nullptr);
    }

    //  comm_sz - 1 steps
    for (int i = 0; i < comm_sz - 1; i++){
        int send_offset = ((my_rank + comm_sz + 1 - i) % comm_sz) * block_size;
        int recv_offset = ((my_rank + comm_sz - i) % comm_sz) * block_size;
        // send the data block to next process
        MPI_Isend(data_buf + send_offset, block_size, MPI_FLOAT, \
            (my_rank + comm_sz + 1) % comm_sz, i, MPI_COMM_WORLD, &request[0]);
        // receive from previous process
        MPI_Irecv(data_buf + recv_offset, block_size, MPI_FLOAT, \
            (my_rank + comm_sz - 1) % comm_sz, i, MPI_COMM_WORLD, &request[1]);

        // Wait for both send and receive operations to complete
        MPI_Wait(&request[1], nullptr);
        MPI_Wait(&request[0], nullptr);
    }
}
```

## 原理

基于环形通信模式的 MPI Allreduce 算法

1. **数据分块**：
    - 将输入数据（即 `sendbuf`）分成 `comm_sz` 个数据块，每个数据块的大小为 `block_size`

2. **第一阶段**：
    - 共 `(comm_sz - 1)` 步。每一步中每个进程将自己的数据块发送给下一个进程，同时接收来自上一个进程的数据块。
    - 在第 `k` 步中，进程 `my_rank` 将位于 `(my_rank - k) % comm_sz` 的数据块发送给进程 `(my_rank + 1) % comm_sz`。同时，进程会从进程 `(my_rank - k - 1) % comm_sz` 接收数据块，并将其累加到自己的数据块中。

3. **第二阶段**：
    - 进行 `(comm_sz - 1)` 步。在每一步中，每个进程将自己的数据块发送给下一个进程，并且接收来自上一个进程的数据块。
    - 在第 `k` 步中，进程 `my_rank` 将位于 `(my_rank + 1 - k) % comm_sz` 的数据块发送给进程 `(my_rank + 1) % comm_sz`。同时，进程会从进程 `(my_rank - k) % comm_sz` 接收数据块，并将其保存到自己的数据块中。

4. **数据累加**：
    - 这样，经过多轮的通信后，每个进程的数据块中包含了所有进程的数据的累加和。

5. **并行通信**：
    - 使用非阻塞的 MPI_Send 和 MPI_Recv 操作来进行并行通信，以提高通信效率。在每一步中，发送和接收操作是同时进行的，进程不必等待对方的数据发送或接收完成。

## 性能测试

测试 $4\times 1 $进程下 10 轮通信量为 100000000 的运行时间。

| Thread      | Rounds | Comm Volume | MPI Allreduce | Naive Allreduce | Ring Allreduce |
| ----------- | ------ | ----------- | ------------- | --------------- | -------------- |
| $1\times4$  | 10     | 100000000   | 3102.13 ms    | 5631.893 ms     | 3001.24 ms     |
| $4\times1$  | 10     | 100000000   | 2571.22 ms    | 4925.132 ms     | 2237.61 ms     |
| $4\times2$  | 10     | 100000000   | 3098.86 ms    | 6491.02 ms      | 2985.64 ms     |
| $4\times4$  | 10     | 100000000   | 4287.224 ms   | 7793.011 ms     | 3585.459 ms    |
| $4\times 2$ | 10     | 10000000    | 342.823 ms    | 657.418 ms      | 283.193 ms     |
| $4\times2$  | 10     | 1000000     | 35.3492 ms    | 52.9048 ms      | 32.0041 ms     |