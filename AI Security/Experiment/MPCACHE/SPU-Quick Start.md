页面分为四个部分：Program with JAX、Program with SPU、Logistic regression、Visibility inference

用户只需要编写：
```Python
def greater(x, y):
    return jnp.greater(x, y)
```
SPU就可以在正确配置设备和秘密输入后自动完成包括秘密分享、程序编译、底层MPC调用等过程。

JAX 是 Google 开发的一个高性能数值计算和机器学习框架，能够将 Python 描述的数值计算转换为编译器可以处理的计算表示，使用NumPy的编程语法。
```Python
import numpy as np
import jax.numpy as jnp
```
因此计算两个矩阵相乘变成：
```Python
z = np.matmul(x, y)
z = jnp.matmul(x, y)
```
两者的写法基本一致，但jax可以将计算逻辑提取出来，交给编译器处理。
想实现一个计算$z = x\times y + x$需要考虑：
1.如何将x、y转换为秘密份额
2.使用什么安全乘法协议
3.如何执行秘密份额加法
4.哪些操作需要参与方通信
5.如何存储结果及恢复明文结果
而使用JAX只需要描述计算本身：
```Python
def compute(x, y):
    return x * y + x
```
生成逻辑处理后的计算图，SPU根据XLA HLO就可以结合输入数据和MPC决定如何执行操作。

## SPU是如何选择协议的？怎么完成从PYU设备的输入数据到SPU设备隐私数据的秘密分享工作的？
在spu/distributed.py可以启动节点设置config，node0-2分别需要映射到5个不同的角色（P1/P2/SPU），SPU中将node0-2映射到另一组端口中执行秘密计算，其中P1/P2表示PYU，完成明文Python的功能，包括模型和数据的明文输入。
```Python
ans = ppd.device("SPU")(greater)(x, y)
```
在spu/distributed_impl中定义了SPU的class类，关注Class JaxFunction部分，先检查输入的传入参数是否位于目标设备上。此时数据都在PYU设备中，需要转换到目标设备SPU中，因此经过一系列调用通过PYU2SPU函数定义，有：
```Python
spu_io = spu_api.Io(wsize, spu_config)
```
此时涉及到了api.py中的Io函数，而这一步也就完成了对MPC协议的选择过程。

==🔴针对协议的选择，需要经过以下过程：==
1.class Io中init部分对C++源码的引用进行了调用：
```Python
self._io = libspu.IoWrapper(world_size, config.SerializeToString())
```
这种调用的定义源于libspu.cc中：
```C++
  py::class_<IoWrapper>(m, "IoWrapper", "SPU VM IO")
      .def(py::init<size_t, std::string>())
      .def("MakeShares", &IoWrapper::MakeShares, "Create secret shares",
           py::arg("arr"), py::arg("visibility"), py::arg("owner_rank") = -1)
      .def("GetShareChunkCount", &IoWrapper::GetShareChunkCount, py::arg("arr"),
           py::arg("visibility"), py::arg("owner_rank") = -1)
      .def("Reconstruct", &IoWrapper::Reconstruct);
```
2.IoWrapper定义了ptr_指针，ptr_指针指向了device/io.cc的ioclient：
```C++
ptr_ = std::make_unique<spu::device::IoClient>(world_size, config);
```
ioclient中对base_io_进行了定义，利用mpc/factory.cc针对config的protocol设置选择了MPC协议IO形式makeaby3io.
```C++
base_io_ = mpc::Factory::CreateIO(config_, world_size_);
```
```C++
case ProtocolKind::ABY3: {
      return aby3::makeAby3Io(conf.field(), npc);
```
在aby3/io.cc中对pc数量核验并创建aby3相关的数据类型，返回一个aby3io对象。此时base_io_就指向了刚创建的aby3io对象。
到这里则协议选择已完成，但还没有对输入数据执行秘密分享。

==🔴针对输入数据的秘密分享，需要经过以下过程：==
1.回到PYU2SPU函数中，spu_io已经通过api.py定义完成了，此时再进行秘密分享工作，执行spu_io.make_shares()，实际就是调用了IoWrapper的MakeShares()方法：
```Python
.def("MakeShares", &IoWrapper::MakeShares, "Create secret shares")
```
2.同样这里直接调用了IoClient::makeShares方法：
```Python
const auto shares = ptr_->makeShares(
        view, static_cast<spu::Visibility>(visibility), owner_rank);
```
3.以整数输入为例，先将输入数据编码到指定环上，再执行base_io_，这就是进入aby3秘密分享的关键位置，所以base_io_->toShares实际就是Aby3IO::toShares：
```C++
DataType dtype;
NdArrayRef encoded = encodeToRing(
    bv, config_.field(), fxp_bits, &dtype
);

std::vector<NdArrayRef> shares =
    base_io_->toShares(encoded, vtype, owner_rank);
```
4.最终进入Aby3的秘密分享实现，位于mpc/aby3/io.cc的Aby3Io::toShares方法：
```C++
std::vector<NdArrayRef> splits =
      ring_rand_additive_splits(raw, world_size_);
SPU_ENFORCE(splits.size() == 3, "expect 3PC, got={}", splits.size());
std::vector<NdArrayRef> shares;
for (std::size_t i = 0; i < 3; i++) {
      shares.push_back(makeAShare(splits[i], splits[(i + 1) % 3], field));
}
return shares;
```
到这里就完成了数据的秘密分享。

## 为什么jnp.greater()会自动变成安全比较？调用关系又是怎么规定的？里面的程序编译过程是什么？
数据准备和程序编译分别是两条逻辑路径，前面完成了参数的准备，这里再编译程序，最后将两者交给runtime。
最初ppd.device("SPU")(greater)(x, y)逐步完成了SPU设备对象的获取、将Python函数包装为SPU设备函数和调用包装后的设备函数，所以
```Python
spu_device = ppd.device("SPU")
```
返回的是一个SPU Class的实例，由于SPU类继承了Device类：
```Python
class SPU(Device):
    ...
```
所以执行spu_device(greater)就会进入Device.call，调用self.compile(greater)，此处self是SPU对象，所以实际调用的是SPU.compile()：
```Python
elif _FRAMEWORK == Framework.JAX:
       return SPU.JaxFunction(self, fn, static_argnums, copts)
```
==🟠到这里才返回SPU.JaxFunction，最后ans=secure_greater(x, y)此时secure_greater是刚才创建的SPU.JaxFunction对象，JaxFunction(x, y)再次触发call()，到这里才开始处理参数准备路径、程序编译路径和分布式执行路径。==
两种写法具有相同的设备封装效果：
```Python
# 写法一：
def greater(x, y):
    return jnp.greater(x, y)
ans = ppd.device("SPU")(greater)(x, y)

# 写法二：
@ppd.device("SPU")
def greater(x, y):
    return jnp.greater(x, y)
ans = greater(x, y)
```


回到SPU.JaxFunction的call()中，完成了_place_arguments后，将输入设备进行了转换，现在需要解决计算逻辑转换的问题，执行：
```Python
self._compile_jax_func(...)
```
负责将JAX函数编译为SPU能够执行的程序，compile_jax_func()定义：
```Python
def mock_parameters(obj):
    if isinstance(obj, SPU.Object):
        return np.zeros(
            shape=obj.shape,
            dtype=obj.dtype
        )
    return obj
```
对于秘密输入，SPU会创建形状和数据类型相同的模拟参数，SPU在编译阶段不需要获取明文，只需要知道输入是整数张量、张量形状、执行比较运算和输出的张量形状即可。
同时还对输入的可见性进行了传入：
```Python
in_vis = [
    VIS_SECRET,
    VIS_SECRET
]
```
因此传输到SPU编译前端的信息包括greater函数、模拟参数shape和dtype、输入可见性VIS_SECRET，jnp.greater处理公开数据和秘密数据时底层执行方式会不同。


处理完shape和in_vis后，定位greater函数的JAX分析的代码入口位置，在compile_jax_func()调用的spu_fe.compile()函数中，greater函数作为参数进行传入体现在：
```Python
executable, args_flat, out_tree = self._compile_jax_func(
                self.pyfunc, self.static_argnums, self.copts, *args, **kwargs)
```
这里self.pyfunc就是最初定义的greater函数，在compile_jax_func()里的fn参数也是greater函数，也就是说spu_fe.compile()需要将函数、模拟参数和in_vis都传入进去执行JAX的编译分析：
```Python
from . import frontend as spu_fe # 注意这里frontend.py被当作了spu_fe模块

executable, output = spu_fe.compile(
    spu_fe.Kind.JAX,
    fn,              # greater 函数
    mock_args,       # 模拟位置参数
    mock_kwargs,     # 模拟关键字参数
    in_names,
    in_vis,          # 输入可见性
    outputNameGen,
    static_argnums=static_argnums,
    copts=copts,
)
```
进入spu/frontend.py模块，compile()函数针对JAX和Tensorflow两种不同kind执行不同的编译操作，调用_jax_compilation()后才真正触发JAX追踪：
```Python
cfn, output = jax.xla_computation(
    fn,
    return_shape=True,
    static_argnums=static_argnums,
    backend="interpreter"
)(*args, **kwargs)
```
此时JAX会追踪greater()函数内部的jnp.greater(x, y)识别其中的大于比较操作并生成对应的HLO计算程序。输入可见性in_vis不参与JAX的计算图提取，它会在JAX生成HLO后与HLO一起交给SPU编译器，进行后续的可见性推导和安全计算程序转换。


在JAX源码中jnp.greater在JAX ufuncs.py中定义为：
```Python
greater = _comparison_op(np.greater, lax.gt)
```
JAX为lax.gt注册了对应的编译转换规则，使其能转换为比较方向为GT的Compare指令，因此能够得到中间表示为compare(x, y), direction=GT（greater than），描述了比较运算的数学含义，但还并未指定Aby3的安全比较协议。
在spu/utils/frontend.py中使用jax.xla_computation()获取JAX函数对应的XLA HLO程序，随后将得到的ir_text、output封装进source中，传输给C++编译器，位于libspu/compiler/compiler.cc，整个编译过程分为三个阶段：
1.Front End导入HLO，进行可见性推导转换为PPHLO
2.Core执行优化和算子分解
3.CodeGen输出供SPU Runtime使用的程序
转换为PPHLO的规则定义在libspu/compiler/passes/hlo_legalize_to_pphlo.cc的class HloToPPHloOpConverter<stablehlo::CompareOp>类中：
```C++
else if (comp_direction == stablehlo::ComparisonDirection::GT) {
      rewriter.replaceOpWithNewOp<pphlo::GreaterOp>(hlo_op, result_type,
                                                    operands);
```
找到GT方向的compareOp转换，则最终的PPHLO算子为GreaterOp，至此jnp.greater()已经转换为了SPU能够识别的pphlo.greater指令。

回到JaxFunction.call()中，在完成程序编译后，通过线程向各个节点提交执行任务，每个节点获得相同的程序和属于自己的输入份额，各个节点执行builtin_spu_run()：
```Python
# 输入份额放入runtime中
for idx, arg in enumerate(args_flat):
        if isinstance(arg, ValueWrapper):
            rt.set_var(spu_exec.input_names[idx], arg.spu_share)
        else:
            fst, *_ = io.make_shares(arg, spu_pb2.Visibility.VIS_PUBLIC)
            rt.set_var(spu_exec.input_names[idx], fst)
# 执行编译后的程序
rt.run(spu_exec)
# 获取自己的输出份额
values_str = [rt.get_var(name) for name in spu_exec.output_names]
values_meta = [rt.get_var_meta(name) for name in spu_exec.output_names]
```
其中rt.run(spu_exec)会进入C++ Runtime，调用了api.py中的Runtime.run()，后续一系列调用路径为spu/libspu.cc RuntimeWrapper::Run()——device/api.cc device::execute()直到void PPHloExecutor::runKernelImpl()，先看pphlo_executor.cc中C++宏定义：
```C++
STANDARD_BINARY_OP_EXEC_IMPL(GreaterOp, Greater)
```
为GreaterOp生成对应的execute()函数，观察宏定义的模板：
```C++
#define STANDARD_BINARY_OP_EXEC_IMPL(==🟡OpName, KernelName==)                      \
  void execute(OpExecutor *, SPUContext *sctx, SymbolScope *sscope,           \
               mlir::spu::pphlo::OpName &op, const ExecutionOptions &opts) {  \
    addValue(                                                                 \
        sscope, op.getResult(),                                               \
        kernel::hlo::KernelName(sctx, lookupValue(sscope, op.getLhs(), opts), \
                                lookupValue(sscope, op.getRhs(), opts)),      \
        opts);                                                                \
  }
```
所以C++会将OpName替换为GreaterOp，将KernelName替换为Greater，生成：
```C++
void execute(
    OpExecutor *,
    SPUContext *sctx,
    SymbolScope *sscope,
    mlir::spu::pphlo::GreaterOp &op,
    const ExecutionOptions &opts
) {
    addValue(
        sscope,
        op.getResult(),
        kernel::hlo::Greater(
            sctx,
            lookupValue(sscope, op.getLhs(), opts),
            lookupValue(sscope, op.getRhs(), opts)
        ),
        opts
    );
}
```
此函数在编译C++源码的预处理阶段生成，因此在原始.cc文件找不到，其他宏也会生成同名但参数类型不同的函数，形成C++函数重载。
回到runKernelImpl()：
```C++
void PPHloExecutor::runKernelImpl(
    SPUContext *sctx,
    SymbolScope *sscope,
    mlir::Operation &op,
    const ExecutionOptions &opts
) {
    ...

    dispatchOp<
#define GET_OP_LIST
#include "libspu/dialect/pphlo/ops.cc.inc"
    >(this, sctx, sscope, op, opts);
}
```
dispatchOp()中ops.cc.inc是构建过程中自动生成的文件，在这里提供PPHLO算子类型列表，理解为dispatch<AddOp, LessOp, GreaterOp, MaxOp, ...>(this, sctx, sscope, op, opts);将当前需要执行的Op交给dispatch()进行类型匹配，在static void dispatchOp中定义：
```C++
template <typename OpT, typename... MoreOpT>
void dispatchOp(..., mlir::Operation &op, ...) {
    if (auto casted = llvm::dyn_cast<OpT>(op)) {
        execute(executor, sctx, sscope, casted, opts);
    } else {
        dispatchOp<MoreOpT...>(
            executor, sctx, sscope, op, opts
        );
    }
}
```
假设当前指令是pphlo.greater，dispatch会依次匹配算子类型，当匹配到GreaterOp时，casted就具有GreaterOp类型，根据C++函数重载规则，调用的就是当前宏生成的execute()函数。

pphlo_executor.cc中的宏生成了execute()函数，在basic_binary.cc中的宏生成了Greater()函数，前者的函数体需要调用后者核心函数，void execute中：
```C++
kernel::hlo::Greater(
            sctx,
            lookupValue(sscope, op.getLhs(), opts),
            lookupValue(sscope, op.getRhs(), opts)
        )
```
指定了接下来调用kernel::hlo命名空间中的Greater()函数，所以需要找到Greater函数定义，位于kernel/hlo/basic_binary.cc中的宏定义：
```C++
'''
DEFINE中NAME表示需要生成的函数名称
HalFcn表示函数内部需要调用的HAL层函数
'''
#define SIMPLE_BINARY_KERNEL_DEFN(==🟡NAME, HalFcn==)           \
  spu::Value NAME(SPUContext *ctx, const spu::Value &lhs, \
                  const spu::Value &rhs) {                \
    SPU_ENFORCE(!lhs.isComplex() && !rhs.isComplex());    \
    return HalFcn(ctx, lhs, rhs);                         \
  }
  
  SIMPLE_BINARY_KERNEL_DEFN(Greater, hal::greater)
```
宏展开后生成了：
```C++
namespace spu::kernel::hlo {
    spu::Value Greater(
        SPUContext *ctx,
        const spu::Value &lhs,
        const spu::Value &rhs
    ) {
        SPU_ENFORCE(!lhs.isComplex() && !rhs.isComplex());
        return hal::greater(ctx, lhs, rhs);
    }
}
```
调用hal::greater(ctx, lhs, rhs)，位于kernel/hal/polymorphic.cc中：
```C++
Value greater(SPUContext* ctx, const Value& x, const Value& y) {
  SPU_TRACE_HAL_DISP(ctx, x, y);
  SPU_ENFORCE(x.shape() == y.shape());
  return less(ctx, y, x);
}
```
所以忽略宏和辅助函数来看，实际就是提前编写好三个C++函数（void execute、spu::Value Greater、Value greater） ，它们之间就是普通的函数调用关系。C++在头文件声明（.h文件）和命名空间中让编译器无需搜索.cc文件即可将函数和文件联系起来。
polymorphic.cc文件中会针对不同数据类型提供不同的数学运算接口，例如对于输入为整数和浮点数会分别调用i_less和f_less算子，最终比较的操作调用ring.cc中_less()函数执行最高位提取即可。

## 运算是怎么进入MPC协议的？其中的调用过程是什么？
msb进入MPC协议层，在ring.cc中有对_msb()的宏定义：
```C++
IMPL_UNARY_OP(_msb)
```



