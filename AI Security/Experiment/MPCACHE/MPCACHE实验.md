## BF16和FP16区别——本地使用FP16，NVIDIA 2060不支持原生BF16 Tensor Core运算
原文MPCACHE采用BF16计算精度，BF16与FP16都是常用的16位浮点数格式，两者占用的显存相同，但BF16注重数值范围，FP16注重数值精度。

FP16（半精度）
┌────┬───────┬──────
│ 1位 │ 5位指数│ 10位尾数    │
└────┴───────┴──────

BF16（Brain Floating Point）
┌────┬──────────┬───
│ 1位 │ 8位指数   │ 7位尾数  │
└────┴──────────┴───
BF16可以存放更大的数值范围$3.39\times10^{38}$，FP16可以更精确的存放浮点数，BF16和FP16相互切换不会节省内存。
LLM在计算过程中会产生数值大小差异很大的中间结果，例如Attention中矩阵乘法、Sotmax计算、训练过程的梯度，BF16拥有接近FP32的数值范围，同时只占用了一半存储空间。
在Pytorch中，两者分别表示为：
```Python
torch_dtype = torch.bfloat16
torch_dtype = torch.float16
```
MPCACHE涉及Attention Score、Top-K、KV Cache筛选等操作，浮点数精度改变可能影响分数排序，从而改变最终的Token。

注意是否出现Inf、NaN等异常值，在Softmax等数值敏感操作使用FP32计算

## 本地使用GPT-2-0.1B和Llama-3.2-1B方案
GPT-2与Llama主要模型区别在于：
1.注意力机制GPT-2采用MHA，Llama采用GQA
2.位置编码GPT-2采用绝对位置编码，Llama采用RoPE
3.最大上下文GPT-2为1024，Llama为128K
GPT难以覆盖MPCACHE的长文本实验

## 普通Attention、FlashAttention 2和SDPA的区别-本地使用普通Attention和SDPA
普通Attention按照数学公式一步步计算标准注意力计算：
```Python
scores = torch.matmul(Q, K.transpose(-2, -1))
scores = scores / math.sqrt(head_dim)
scores = scores + attention_mask
weights = torch.softmax(scores, dim=-1)
output = torch.matmul(weights, V)
```
中间的Attention Score矩阵占用大量显存，长序列计算开销大且GPU读写次数较多

FlashAttention 2将矩阵划分成小块，通过GPU高速存储器和在线Softmax完成计算，避免显存中完整保存巨大的注意力矩阵：
```Python
# 分块读取Query
for i in range(0, N, block_size):
# 分块读取 Key 和 Value
	for j in range(0, N, block_size):
		# 计算当前块的注意力分数
		S = Qi @ Kj.T / math.sqrt(d)
		# 更新累计输出
		Oi = alpha * Oi + P @ Vj
	# 最终归一化
	O[i:i + block_size] = Oi / l
```
降低了注意力中间张量的显存需求，减少了GPU读写，通常具有更高的长序列计算效率

SDPA全称Scaled Dot Product Attention，即缩放点积注意力，可用Pytorch提供的接口：
```Python
import torch.nn.functional as F

output = F.scaled_dot_product_attention(
    Q,
    K,
    V,
    attn_mask=attention_mask,
    dropout_p=0.0
)
```
SDPA可用根据GPU、数据类型、输入形状和Mask等条件自动选择底层计算方法实现，SDPA本身可用调用FlashAttention后端，也可用使用兼容的Memory-Efficient Attention或Math Backend

MPCACHE中作者仅在Prefill阶段使用了FlashAttention 2，而MPCACHE的核心静态淘汰、动态选择、层次聚类和Decode注意力计算均有独立实现。

## SPU的构建
构建Build就是将源代码转换成计算机能够实际运行和调用的程序的过程，SPU大量使用C++编写，因此需要构建，由.cpp文件编译为.o文件，链接到.so文件才能被CPU执行机器指令。

对于SPU大量C++文件，存在复杂的依赖关系，因此需要Bazel自动管理整个过程，构建包括编译、链接、依赖管理、代码生成等多个步骤。

构建前spu包含重要的部分例如libspu/kernel/hlo（多个算子的源码，包含rank.cc等算子）、libspu/mpc/（打包的多个mpc协议，包含aby3协议等）、spu/libspu.cc（Python与C++绑定代码）等，这些文件描述spu如何工作，但还不能被Python调用。
构建后Bazel会将需要的C++源码编译链接，生成二进制，例如要用到的C++矩阵乘法、C++Top-k实现、C++ABY3实现、C++编译器实现、Python/C++绑定代码一同被Bazel构建为libspu.so，才可以被Python加载调用。

MPCache中作者的Top-k算子：
```Python
def topk(x):
    topk_values, _ = lax.top_k(x, k=50)
    return topk_values
```
该函数本身并没有实现任何秘密分享、三方通信或安全比较协议，但通过调用：
```Python
topk_values = ppd.device("SPU")(topk)(sim_enc)
```
将上层作者的算法在底层SPU中执行秘密分享状态下的Top-k算法。
通过device这样的SPU Python接口调用libspu.so实现C++安全Top-k算子，在ABY3三方安全计算下得到计算结果。

存在两次不同的构建：
第一次构建SPU框架本身，将SPU的C++源码通过GCC/G++、Bazel构建成SPU可运行的计算框架，目的让本地拥有执行安全计算的能力，在首次搭建环境或修改底层C++代码时执行。
第二次构建由SPU编译器编译MPCache的JAX/Pytorch计算表达式，将具体的模型计算或算子转换成SPU能执行的安全计算程序，在实验运行阶段执行。
针对大型C++项目编译，可使用：
```Bash
bazel build -c opt --jobs=1 //examples/python/utils:nodectl
```
限制并行构建任务数量、只构建指定目标及其必要依赖来避免构建整个仓库。

由于MPCache作者替换了原C++的rank.cc，因此在运行阶段需要重新编译和链接受影响的部分。以作者的Top-k为例，调用过程如下：
1.在MPCache应用层的operator_evaluation.py中调用了JAX的lax.top_k和ppd.device("SPU")，将Python函数对象topk本身传入SPU。
2.SPU内部有一个compile()方法，位于spu/utils/distributed_impl.py，SPU支持不同的计算框架前端，包括JAX、TensorFlow、Pytorch等：
```Python
def compile(
    self,
    fn: Callable,
    static_argnums=(),
    copts=spu_pb2.CompilerOptions(),
) -> Callable:

    if _FRAMEWORK == Framework.EXP_TF:
        return SPU.TensorFlowFunction(self, fn, copts)

    elif _FRAMEWORK == Framework.JAX:
        return SPU.JaxFunction(
            self, fn, static_argnums, copts
        )

    elif _FRAMEWORK == Framework.EXP_TORCH:
        return SPU.TorchFunction(self, fn, copts)
```
使用JAX因此进入SPU.JaxFunction(...)，当执行spu_topk(sim_enc)就进入JaxFunction的__call__()方法，主要完成：
```Python
self.device._place_arguments(...)
```
准备安全计算输入，当输入来自PYU设别时会涉及PYU2SPU()转换：
```Python
shares = spu_io.make_shares(x, vtype, owner_rank)
```
这里才真正涉及秘密分享，通过make_shares()转换成Party0-2的秘密份额。
call方法还会完成针对JAX函数的编译：
```Python
self._compile_jax_func(...)
```
将其转换成SPU可用执行的程序，这里数据的秘密分享计算和函数编译是两个不同的过程。
3.在_compile_jax_func()中可用看到SPU创建了与真实输入具有相同形状和数据类型的空数组，因为对于topk函数，生成计算图只需要知道输入的形状和数据类型、执行的算子、k是多少即可，编译器不需要知道真实相似度矩阵中的具体数值。
SPU获取JAX的计算图，利用XLA高级计算中间表示描述矩阵乘法、加法、比较、topk等计算操作，SPU通过JAX提取计算图，因此不需要自己解析Python源代码。例如python的：
```Python
def f(x, y):
    return x + y
```
表示成类似的中间指令：
%0 = parameter(0)
%1 = parameter(1)
%2 = add(%0, %1)
return %2
4.SPU将计算图转换为隐私计算程序，有了计算图和输入属性两类信息，SPU自己的编译器经过中间表示转换XLA HLO到PPHLO（SPU使用的隐私保护计算中间表示），topk通过一个名为mhlo.topk的自定义调用来表示。
5.目前SPU编译器已经生成了指令pphlo.custom_call @mhlo.topk(...)，SPU的Runtime的PPHLO执行器就可以执行指令，通过算子分派器根据执行的指令名称选择对应的底层C++函数：
```C++
if (name == "mhlo.topk")
...
return kernel::hlo::TopK(...);
```
调用函数就位于src/spu/libspu/kernel/hlo/rank.cc.

因此SPU的实现可以抽象为多个层次：
1.应用层operator_evaluation.py——定义topk计算需求
2.编译前端frontend.py——提取JAX计算图
3.编译器转换为PPHLO
4.执行器将PPHLO分派到C++topk算子
5.HLO算子层处理形状和多行调度
6.HAL算子层实现一维topk选择逻辑
7.MPC协议层提供相关计算和通信

HLO和HAL的作用和联系：
通过算子分派器找到了rank.cc中的Topk，还需要调用HAL，这是为了避免算子实现与底层MPC协议高度耦合，难以支持多个不同的MPC协议。
HLO为高级算子层，实现PPHLO指令对应的高级计算操作；HAL为硬件抽象层，提供独立于具体密码协议的通用计算能力；MPC协议实现具体运算及通信。

SPU的Runtime执行完算子分派后，HLO高级算子层（libspu/kernel/hlo/）主要定义的是Topk、Sort、Gather、Convolution等关于算子组织的计算逻辑，HAL定义的是add、mul、less、reshape、topk_1d等关于定点数计算的通用算法。

HLO需要解决包括输入张量维度、处理行数、max/min、串行执行还是并行执行、结果重新组合成输出张量等问题，在组织整个Topk计算的过程中就已经多次调用了HAL，因此HLO负责将多个计算能力组织成符合topk的完整高级算子。
HLO::TopK()
    │
    ├── HAL::reshape()       调整形状
    ├── HAL::slice()         提取一行
    ├── HAL::topk_1d()       执行一维 Top-k
    ├── HAL::concatenate()   拼接结果
    └── HAL::reshape()       恢复输出形状
HLO::Topk()——HAL::topk_1d()——HAL::公开计算/安全计算——MPC

HAL底层提供不同MPC的实现，在项目初始化时3pc.json中指定了protocol，SPU初始化时将ABY3的底层算子注册到上下文ctx中，HAL通过ctx使用已注册的底层计算能力：
```C++
hal::greater(ctx, x, y);
```
不同的ctx可以对应不同MPC协议实现，因此更换MPC协议无需修改MPCache的上层算法代码。

Millionaire.py文件
millionaire文件演示了以ABY3协议展开，数据从明文输入、秘密分享、安全比较、秘密分享结果到明文恢复的完整过程。

millionaire.py中使用compare()：
```Python
@ppd.device("SPU")
def compare(x, y):
    return jnp.maximum(x, y)
```
@ppd.device("SPU")是Python的装饰器语法，在功能上等价于：
```Python
def compare(x, y):
    return jnp.maximum(x, y)

compare = ppd.device("SPU")(compare)
```
compare函数被重新包装，所有原compare(x, y)实际上调用的是SPU包装后的对象，这是自动化操作的起点，前面import spu.utils.distributed as ppd，ppd为模块名，所以这里对应distributed中的device函数，在distributed中：
```Python
from .distributed_impl import (
    RPC,
    PYU,
    SPU,
    Framework,
    init,
    device,
    get,
    ...
)
```
实际调用的是distributed_impl.device()，device类中：
```Python
def __call__(self, fn: Callable, *comp_args, **comp_kwargs):
        """Device as a decorator, convert a pyfunc to a device function"""
        return self.compile(fn, *comp_args, **comp_kwargs)
```
通过call()调用了SPU.compile()判断当前使用的机器学习框架：
```Python
if _FRAMEWORK == Framework.EXP_TF:
            return SPU.TensorFlowFunction(self, fn, copts)
        elif _FRAMEWORK == Framework.JAX:
            return SPU.JaxFunction(self, fn, static_argnums, copts)
        elif _FRAMEWORK == Framework.EXP_TORCH:
            return SPU.TorchFunction(self, fn, copts)
```
由于millionaire中默认使用了JAX，则返回JaxFunction，原来compare函数变成了一个SPU.JaxFunction对象，JaxFunctio类call：
```Python
def __call__(self, *args, **kwargs):
            args, kwargs = self.device._place_arguments(*args, **kwargs)

            executable, args_flat, out_tree = self._compile_jax_func(
                self.pyfunc, self.static_argnums, self.copts, *args, **kwargs
            )
```
先执行device类的place_arguments()检查输入数据是否位于当前计算设备，并在需要时进行设备转换，return tree_map()会遍历输入参数，对每个设备对象执行：
```Python
Device.move(obj, self)
```
由于原compare(x, y)中x,y都来自PYU，目标设备为SPU，因此device.move()根据映射表TRANS_KERNELS获取Device.TRANS_KERNELS[PYU, SPU]，最终return到PYU2SPU函数。

