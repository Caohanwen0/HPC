# 画折线图
import matplotlib.pyplot as plt
x_label = "STRIDE"
x = [1,2,4,8,16,32]
y_label = 'BANDWIDTH'
# | stride / bitwidth | 2         | 4         | 8         |
# | ----------------- | --------- | --------- | --------- |
# | 1                 | 4240.2989 | 8001.3141 | 8652.1314 |
# | 2                 | 4305.5238 | 4325.9214 | 4336.5212 |
# | 4                 | 2164.1331 | 2036.412  | 2169.1521 |
# | 8                 | 832.4921  | 1015.124  | 1091.1415 |
# | 16                | 430.1091  | 507.2256  | 549.532   |
# | 32                | 213.4471  | 253.541   | 548.269   |
y_1 = [4240.2989, 4305.5238, 2164.1331, 832.4921, 430.1091, 213.4471]
y_1_name = "BITWIDTH = 2"
y_2 = [8001.3141, 4325.9214, 2036.412, 1015.124, 507.2256, 253.541]
y_2_name = "BITWIDTH = 4"
y_3 = [8652.1314, 4336.5212, 2169.1521, 1091.1415, 549.532, 548.269]
y_3_name = "BITWIDTH = 8"

plt.plot(x, y_1, label=y_1_name)
plt.plot(x, y_2, label=y_2_name)
plt.plot(x, y_3, label=y_3_name)
plt.xlabel(x_label)
plt.ylabel(y_label)
plt.title('BANDWIDTH VS STRIDE')
plt.legend()
# save
plt.savefig('bandwidth_vs_stride_.png')

