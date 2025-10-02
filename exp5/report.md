# exp5

## 实验结果

<img src="../../../../../Library/Application%20Support/typora-user-images/Screen%20Shot%202024-04-22%20at%2023.29.42.png" alt="Screen Shot 2024-04-22 at 23.29.42" style="zoom:50%;" />

| Version   | 时间    |
| --------- | ------- |
| baseline  | 4529 us |
| auto simd | 524 us  |
| intrinsic | 526 us  |

## 代码

```c++
#include "aplusb.h"
#include <x86intrin.h>

void a_plus_b_intrinsic(float* a, float* b, float* c, int n) {
    __m256 am, bm, cm;
    for (int i = 0; i < n; i += 8){
        am = _mm256_load_ps(&a[i]);
        bm = _mm256_load_ps(&b[i]);
        cm = _mm256_add_ps(am, bm);
        _mm256_store_ps(&c[i], cm);
    }
}
```



