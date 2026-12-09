KV Cache Quantization+Selection工作主要分为两个路线：
1.先用低比特表示快速估计相关性，再选择少量KV做注意力计算
——《FIER: Fine-Grained and Efficient KV Cache Retrieval》
2.先判断Token的重要性，再决定保留高精度、低比特量化还是直接删除
——《HqeKV: Towards Hybrid Quantization and Eviction for KV Cache》

其他研究方向：
1.相同KV内存预算下，保留更多低精度的Token可能优于保留更少高精度的Token
2.对应MPCACHE的IA、IC、UIA改变成全精度保留、量化可恢复层、永久删除
3.重要性驱动的混合精度，Selection决定量化精度而不是决定是否参与注意力计算
4.Gossamer：在恒定内存预算下动态选择量化、合并或淘汰操作

Long-Context LLMs：
模型支持的上下文长度已经从早期的4k token逐渐扩展到10M token，上下文越长，模型能够在一次推理中接收的信息越多，长程推理需要保留大量中间步骤、候选答案和历史证据；In-context learning中模型从提示词中学习任务规则，多模态任务对于上下文长度有很高的要求。

==🔴Quest的形式化：==
将每个page包含$L$个token，通常$L=16$或$L=32$，长度为$l$个token的Cache划分成page，构造每个page中最大、最小向量，对于page $P$，Quest预先计算两个代表向量：
$$
\begin{aligned}
& k_P^{\max } \in \mathbb{R}^{1 \times d} \\
& k_P^{\min } \in \mathbb{R}^{1 \times d}
\end{aligned}
$$
分别保存该page在每个维度上的最大值和最小值，在第$j$个维度上，有：
$$
\begin{aligned}
& k_{P, j}^{\max }=\max _{k_i \in P} k_{i, j} \\
& k_{P, j}^{\min }=\min _{k_i \in P} k_{i, j}
\end{aligned}
$$
最大值和最小值可能来自页内不同token，因此不是一个真实token的Key，而是page的摘要，Quest逐元素计算，在两个向量和隐藏维度上取最大值：
$$
s_P=\max _{i=1, \ldots, d}\left(\max \left(\alpha_i^{\max }, \alpha_i^{\min }\right)\right)
$$
==🟡注意这里是先针对每个维度$i$上的$qk$计算取最大值，再针对所有维度上的最大值取最大值。==
Quest对每个page只读取两个FP16向量（最大和最小向量）因此筛选阶段的数据读取量为$2 \times d \times 16 \times \frac{\ell}{L}$，除以完整的KV Cache大小：
$$
\frac{2 \times d \times 16 \times \ell / L}{\ell \times d \times 16}=\frac{2}{L}
$$
当page越大筛选越便宜，page越小，读取成本越高。
==🔴注：==真实的page内最大点积是$s_P^{\text {true }}=\max _{k_t \in P} \sum_{i=1}^d q_i k_{t, i}$，先对同一个真实token的全部d个维度求和，再在page内token之间取最大值，而$s_P$只是所有维度中最大的单维乘积，因此还是会导致两个问题出现，假设$q=[1,1]$，Page A中有一个重要token $k_A=[6,6]$，Page B中有一个不重要token $k_B=[7,-100]$，真实点积结果$q k_A^T=1 \times 6+1 \times 6=12$和$q k_B^T=7-100=-93$，但$s_A=6,s_B=7$，仍会选择Page B，淘汰掉真实高分Page A。
即使使用各维度求和的形式也无法避免淘汰含重要性token的page。

传统的KV Quantization：
完整的KV Cache通常使用FP16或BF16存储，假设每个元素占16bit，那么量化到4bit或2bit可以显著减少KV Cache存储空间、显存带宽、读取延迟和低比特注意力计算成本，希望最小化注意力分数误差：
$$
\sum_i\left(q k_i^T-q \tilde{k}_i^T\right)^2
$$
传统量化很难做到1bit，因为Key或Value中存在离群值，不同通道的数值范围差异很大，压缩到1bit，每个元素只能表达两个状态，即使加入缩放参数，也很难重建所有KV分量和注意力分数和输出，传统KV量化通常需要分组策略、通道级缩放、离群值处理等处理操作。
Fier与最小化目标不同，只要求量化后选出的Top-k与全精度Top-k尽量重合：
$$
\operatorname{TopK}\left(q \tilde{K}^T\right) \approx \operatorname{TopK}\left(q K^T\right)
$$
## ==🟠FIER: Fine-Grained and Efficient KV Cache Retrieval for Long-context  LLM Inference==
目的：用低成本的1-bit Key近似注意力，为所有Token做一次粗筛，再只对重要的Top-k token使用原始KV进行精确注意力计算

已有压缩方法存在的问题：
StreamingLLM、H2O、SnapKV等永久保留某些重要的token，例如开头token、最近token或历史累计注意力较高的token，这样会导致此前淘汰的token在之后无法找回来的问题。
Quest、ArkVale、PQCache等会根据当前query动态找回相关KV，但为了降低检索本身的成本，通常会以page或cluster为单位检索，重要token在长上下文中往往是稀疏的、分散且随query变化，一个page或cluster中可能包含重要与无关token，因此会出现：
1.为了一个重要token读取太多无关token
2.整体分数低但遗漏了少量关键token
（MPCACHE通过使用Sim计算的上界表示也无法避免这种问题）

FIER在不扫描完整高精度KV Cache的前提下，实现精确到单个token的动态KV检索，保持足够低的检索开销：==🟡将Key Cache分组量化为1bit——利用量化Key估算所有token的重要性——在token级别选择top-k——对选中的token做精确的注意力计算==
因此1bit只负责筛选token，最终注意力计算按仍使用原始KV计算，只需要保证1bit量化不会导致top-k的token与非top-k的token之间的排名次序不会发生变化。

token的重要性取决于当前的Query $q$，这也是Eviction方法在多轮对话和长对话中容易失败的原因
retrieval方法更适合动态检索符合长上下文问答的实际需求，为了知道哪些token重要，需要Query与所有Key的注意力计算，如果直接使用全精度Key给所有token打分，那么筛选成本本身接近Full KV Attention，由此引申出page-level retrieval（每$n$个token分成一页），算法不逐个token计算重要性，Quest保存每个维度上的最小值和最大值，用摘要估计整个page与当前Query的相关性。

FIER观察到关键token的稀疏分布特征，认为选择粒度与token的实际分布不匹配，不存在一套对所有Query都最优的固定KV子集。
作者观察到Key被量化到只有1bit后，注意力分数的具体数值会发生明显变化，但Top-k token的集合却大体保持不变，传统KV量化要求$q \tilde{K}^T \approx q K^T$尽量接近全精度结果，Fier用能够接受的较大的数值误差换取极低的计算成本。

观察1：token的重要性取决于Query的不同，此外高重要性token分散在不同的区域中，不会出现连续的情况，因此page方法检索会出现假阳性和假阴性的不准确情况
观察2：即使量化到1bit，Top-k仍然大体保持稳定，原始Key Cache为$K \in \mathbb{R}^{\ell \times d}$，第$i$个token的Key是$k_i \in \mathbb{R}^{1 \times d}$，量化过程可以写为：
$$
k_i^Q=\operatorname{Round}\left(\frac{k_i-z_i^K}{s_i^K}\right)
$$
涉及偏移参数和缩放参数，反量化的近似值表示为$\tilde{k}_i=k_i^Q \odot s_i^K+z_i^K$，Fier的1bit表示只有两个取值，算法中表示为$K_Q \in\{-1,1\}^{\ell \times d}$，使用量化注意力完成候选筛选。

==🔴为什么Top-k对量化误差相对稳定？==
设全精度注意力分数为$s_i=q k_i^T$，量化近似分数为$\tilde{s}_i=q \bar{k}_i^T$，假设Top-k最低分token与非Top-k最高分token的最小间隔为$m$，定义$m=s_{\text {Top－k最低 }}-s_{\text {非Top－k最高 }}$，如果每个分数的近似误差最多降到$m/2$，那么最坏情况为Top-k token被低估$m/2$或非Top-k token被高估$m/2$，因此两者不会发生严格的排名反转。

==🔴为什么量化后的1bit Key为什么不直接参与近似注意力计算中，还要用反量化的Key来参与近似注意力计算？==
1bit Key表示的是编号，而不是原数值，每个原始Key元素只能被编码为$-1$或$+1$，也就是：
$$
\begin{aligned}
& K_Q=-1 \Rightarrow \tilde{K}=z^K-s^K \\
& K_Q=+1 \Rightarrow \tilde{K}=z^K+s^K
\end{aligned}
$$
若只使用1bit Key会把注意力变成符号相似度表示，加入$s,z$后得到原点积的粗略近似：
$$
\tilde{s}_t=q \tilde{k}_t^T=\sum_{i=1}^d q_i\left(K_{Q, t, i} s_{t, i}+z_{t, i}\right)=\sum_{i=1}^d q_i s_{t, i} K_{Q, t, i}+\sum_{i=1}^d q_i z_{t, i}
$$
分组量化实现组内共享缩放参数$s$和偏移参数$z$，但共享的参数不代表组内所有元素都变成相同值，按通道分组的意思是对每一列沿token方向把连续$g$个数分成一组，例如原始$K$写成：
$$
K=\left[\begin{array}{cccc}
K_{1,1} & K_{1,2} & \cdots & K_{1, d} \\
K_{2,1} & K_{2,2} & \cdots & K_{2, d} \\
\vdots & \vdots & & \vdots \\
K_{\ell, 1} & K_{\ell, 2} & \cdots & K_{\ell, d}
\end{array}\right]
$$
若$g=4$，则第一个通道可以分成：
$$
\begin{aligned}
& {\left[K_{1,1}, K_{2,1}, K_{3,1}, K_{4,1}\right]} \\
& {\left[K_{5,1}, K_{6,1}, K_{7,1}, K_{8,1}\right]}
\end{aligned}
$$
每个token分组$\times$通道拥有一对共享参数$s_{r,c},z_{r,c}$，其中$r,c$表示token分组编号和通道编号，对于同组元素可以映射到低档和高档，因此对于同一组来说，两个量化Key拥有相同的bit，那么在这个通道上确实不能再区分了，这是1bit量化导致的信息损失。
但对于token整体来说，虽然一个通道只有两个档位，但一个token的Key有$d$个通道，多个token即使在某些通道拥有相同的bit，在其他通道仍不相同，每个token相当于是一个$d$长度的二值表示，形成$2^d$个不同组合。因此：
1.bit不同可区分为两个量化档位
2.bit相同在该通道上无法区分
3.多个通道的bit组合不同，token整体仍可区分
4.全部通道bit 都相同则无法区分
==🔴注：==若相邻两个token的二值表示完全相同，且落在同一组，因为共享了相同的$s,z$参数，反量化后近似Key也完全相同，因此无法区分，这对$g$有着严苛的要求，但这种情况几乎不会出现。

==🔴量化前正常执行注意力分数计算，应该是FP16与FP16的乘法计算，量化后的参数仍然为FP16，为什么会减少注意力分数计算成本呢？==
1.将1bit Key反量化成FP16，再按FP16矩阵乘法计算不一定会减少计算量，甚至增加反量化开销。Fier的收益主要体现在数据搬运量和缩小最终注意力范围。
普通注意力分数计算中$q_c$和$K_{t,c}$都是FP16，对于每个Key元素，需要从显存读取16bit，Fier读取时基于$g$个元素的分组读取每个Key元素的1bit编码、共享的两个FP16参数$s,z$，平均到每个Key元素，读取量为：
$$
1+\frac{2 \times 16}{g}=1+\frac{32}{g} \quad \text { bit }
$$
相对于FP16会大大减少显存读取量，在长上下文中注意力通常收到显存带宽限制，因此减少读取量会带来明显收益，即便仍使用FP16运算。
2.从传统注意力分数计算出发，计算单个token的注意力分数需要$d$次的FP16乘法运算。
在FIER的运算中，组内的$s,z$可以复用，对于近似注意力分数$\tilde{a}_t=\sum_c\left(q_c s_{r, c}\right) K_{t, c}^Q+\sum_c q_c z_{r, c}$，可以先计算$u_{r, c}=q_c s_{r, c}$，需要$d$次的FP16乘法运算，此外计算$b_r=\sum_c q_c z_{r, c}$，需要$d$次的FP16乘法运算，因此从单个token的计算次数出发，甚至FIER中需要$2d$次的FP16乘法运算，再从可复用的角度出发，组内$g$个元素都共享这两个计算结果（不同维度不同分组），可以分摊单个token计算成本：
$$
\frac{2 d}{g}
$$
只要$g$大于2，一般FP16乘法数量减少。==🟡这里与全精度注意力分数计算去比较==，
3.与Quest分page做Top-k比较，由于FIER基于token级去做Top-k，所以FIER能够精确选出所有重要token，不会出现遗漏或非重要token占用过多的问题，所以FIER可以使用更小的Top-k的k值，选出更小的Key Cache子集，最后精确注意力计算时减少了计算成本，甚至性能会更好。
附录中实验结果表明，重要性估计并没有更快，甚至token Top-k的召回更慢。


使用Key Cache Access Ratio（CAR）分析效率，设token数量$l$，每个token的Key维度$d$，FP16每个元素16bit，完整的Key Cache大小为$ld\times16 bit$，Fier需要$ld\times1 bit$，每组还要保存两个FP16参数（缩放参数和偏移参数），组大小为$g$，全部通道的参数大小是：
$$\frac{\ell}{g} \times d \times 2 \times 16$$
总选择读取量除以完整FP16 Key Cache：
$$
\mathrm{CAR}_{\text {select }}=\frac{\ell d \times 1+(\ell / g) d \times 2 \times 16}{\ell d \times 16}=\frac{1+32 / g}{16}
$$
Quest在page size $L=16$时，$\mathrm{CAR}_{\text {Quest }}=\frac{2}{L}=\frac{2}{16}=12.5 \%$，FIER选择$g=32$时与Quest的访问比例相同，在相同$12.5\%$的访问量下，Quest为每16个token生成一个page决策，Fier为每个token生成独立得分，具有很大的优势。

Evaluation：
设置三类任务：
1.PG19，长文本语言建模，平均长度约70k token，评价指标为困惑度：
$$
\mathrm{PPL}=\exp \left(-\frac{1}{N} \sum_{i=1}^N \log p\left(x_i \mid x_{<i}\right)\right)
$$
考察模型在长文本连续生成中是否准确预测后续token，如果重要历史信息被遗漏，困惑度会上升。
2.LongBench，选择六个子数据集，更加接近真实应用情况。
3.Passkey Retrieval，远距离精确信息召回，通常会把一把简单数字隐藏在大量无关文本中，要求模型通过Query找出来，纯粹测量模型的远距离召回能力。

不是所有层都使用Top-k KV，模型前两层仍使用完整的KV Attention，浅层注意力对局部特征和表示构建比较敏感，过早压缩容易损害模型质量。

Insight Verification：验证检索准确性，检查FIER与全精度注意力真正选出的token有多大重合，先使用全精度注意力选出真实Top-64 token作为参考集合$S_{\text {full }}=\operatorname{Top64}\left(q K^T\right)$，再分别使用Quest size16/size8、FIER size32得到各自的token集合$S_{method}$，召回率定义为：
$$
\text { Recall }=\frac{\left|S_{\text {method }} \cap S_{\text {full }}\right|}{\left|S_{\text {full }}\right|}
$$
==🔴矛盾点：==附录D中明显当k值不同时重要性估计和top-k召回的时间也会不同，而在图8中，Seqlen相同时，不同的KV Cache Size中重要性估计和top-k召回时间都是相同的。
重要性估计主要取决于完整的上下文长度，基本不依赖最终选择多少个token。top-k召回必然依赖k，选择2048个通常比选择512个更慢，最终注意力计算与k直接相关。

## ==🟠HqeKV: Towards Hybrid Quantization and Eviction for KV Cache in  Long-Context LLM Inference：==
目的：HqeKV不再把KV Cache看成统一量化或直接删除的二选一，而是根据每部分缓存的重要性，在FP16、4bit、2bit、1bit、删除五种处理方式之间自动分配。
  
目前量化和淘汰方法存在三个问题：
1.压缩方法粒度过粗，只有统一低精度或保留/删除，无法平滑匹配KV重要性的连续性
2.多数方法只看重累计注意力权重，即主要利用Key的信息，忽略Value；少数方法考虑Value但缺少充分依据
3.不同位宽使用同一种量化方式，实际上4bit、2bit、1bit的最佳量化策略并不相同

HqeKV采用五级压缩方式的同时，针对Key使用通道级压缩、针对Value使用token级压缩，KV被分成大小为$G$的块，以块内token的平均重要性代表该块。
定义Key的重要性为累计注意力权重，Value的重要性为累计注意力权重$\times$该Value token的数值范围（作者认为向量的数值范围越大，量化或删除造成的转换误差通常越大）

给定平均的显存预算，例如3.2bit，系统自动决定多少缓存使用4bit、2bit、1bit和被淘汰，约束：
$$
\begin{aligned}
& 4 \delta_1+2 \delta_2+\delta_3=B_{\mathrm{avg}} \\
& \delta_1+\delta_2+\delta_3+\delta_4=1
\end{aligned}
$$

==🔴Quantization Strategies：均匀量化和归一化量化==
对不同的bit采用不同的量化策略，共同目标是：用$b$个bit表示原来的浮点数，每个数只能选择$2^b$个代表值，区别在于这些代表值如何摆放。
==🟡均匀量化==把数据范围$[min(x),max(x)]$等宽切分，量化步长为$s=\frac{\max (x)-\min (x)}{2^b-1}$，原始数据$x_i$被编码：
$$
q_i=\operatorname{round}\left(\frac{x_i-\min (x)}{s}\right)
$$
反量化时$\hat{x}_i=q_i s+\min (x)$，均匀量化中各量化等级间距完全相等，实现简单计算速度快，但容易受异常值的影响（因为涉及最值的计算）
==🟡归一化量化==把袁术数据标准化$x_i^{\prime}=\frac{x_i-\mu}{\sigma}$，其中$\mu, \sigma$表示均值和标准差（不同分组都进入类似的统一坐标系），假设位宽为$b$，选择标准正态分布的一组分位点作为量化中心$C=\left\{c_0, c_1, \ldots, c_{2^b-1}\right\}$：
$$
c_j=\Phi^{-1}\left(p_j\right)
$$
其中$p_j$再概率轴上等间距，$c_j$在数值轴上通常不等间距。对于标准化的数值$x_i^{\prime}$，需要从码本中选择合适的码点，采用距离计算$\int_{\min \left(c_j, x_i^{\prime}\right)}^{\max \left(c_j, x_i^{\prime}\right)} \phi(u) d u$，等价于$\left|\Phi\left(x_i^{\prime}\right)-\Phi\left(c_j\right)\right|$，也就是比较两者在正态分布概率空间中的距离，则量化索引可以理解为$q_i=\arg \min _j\left|\Phi\left(x_i^{\prime}\right)-\Phi\left(c_j\right)\right|$，也就是距离最小的码点。$C\left[q_i\right]$查表把每个标准化后的$x_i^{\prime}$映射到最合适的正态分布分位点$c_j$，反量化时$\hat{x}_i=c_j \sigma+\mu$。
归一化量化会让大部分数据集中在均值附近，服务于高概率区域。
所以1bit量化采用归一化量化，若采用均值量化只会出现最大值和最小值，误差太大，4bit和2bit便可以采用均匀量化

==🔴为什么现有方法都只关注Key？==
现有方法大多数都集中处理Key是因为累计注意力权重由Q和K决定的，通过相似度处理可以直观看出token对于Query的重要性，而注意力输出还需要Value参与，只根据累计注意力判断重要性，可能低估某些Value数值变化较大的token。
而Value的作用不像Key一样可以通过注意力权重来体现，用低成本指标来描述Value量化或删除后的损失并不明显，HqeKV后续对Value range进行处理。

==🔴概率密度：==
离散形式下例如投色子，$X$只能取得1-6六个离散数字，因此有$P(2 \leq X \leq 4)=P(X=2)+P(X=3)+P(X=4)$，本质就是把各个可能值的概率加起来。
连续变量情况下，$\xi$是连续数值，刚好等于一个精确数值的概率理论上为0，但这并不是说精确值附近不会出现数据，而是精确值没有宽度，因此经常讨论连续变量中一段区间的概率。不能为实数点直接分配概率，而是用一个函数描述每个位置附近的数据密集程度，就是概率密度$p(\xi)$。
对于标准正态分布，0附近的概率密度最高，远离0则密度下降，$p(0) \approx 0.399$只表示0附近的概率集中程度。
从密度得到概率：取一个很小的区间$[\xi, \xi+d \xi]$，区间宽度为$d \xi$，如果这个区间足够小，那么落在其中的概率近似为：
$$
P(\xi \leq X \leq \xi+d \xi) \approx p(\xi) d \xi
$$
小区间的概率等于概率密度$\times$区间宽度。
那么积分$P(a \leq \xi \leq b)=\int_a^b p(\xi) d \xi$就把$a$到$b$之间所有的极小区间的面积相加，也就是计算概率密度曲线下面的面积，表示落在区间$[a,b]$内的概率是多少。
==🟡应用到平均量化误差中，==量化时，一个原始数$\xi$被替换成量化中心$c_j$，可以计算平方误差，但是不同$\xi$出现的可能性不同，所以不能认为所有位置同等重要，一个极小区间内，数值落在这里的概率为$p(\xi) d \xi$，如果落在这里就会产生误差$\left(\xi-c_i\right)^2$，因此极小区间的总体平均误差贡献是$\left(\xi-c_i\right)^2 p(\xi) d \xi$，整个量化区间$I_i$中所有极小区间的贡献加起来就可以表示为：
$$
\int_{I_i}\left(\xi-c_i\right)^2 p(\xi) d \xi
$$
得到了所有量化为$c_i$的数，对总体期望误差的贡献。

HqeKV根据用户给出的可用显存和平均位宽预算，内置优化器自动确定多少KV分别使用4bit、2bit、1bit、FP16或淘汰，并在显存限制下自动决定各个决策的边界。

==🔴V range——转换损耗与Range之间的关系：==
HqeKV针对Key和Value采用不同的重要性指标：
$M_K=$ 累计注意力
$M_V=$ 累计注意力 $\times \mathrm{V}$ Range
因此同一个token的K和V不一定获得相同精度，分别都拥有FP16、4bit、2bit、1bit和淘汰五个输出区域，独立进行分配。

对V量化后产生量化误差$\hat{V}=V+\Delta V$，量化后的注意力输出误差$\propto A_i \times\left\|\Delta V_i\right\|$，分别表示注意力权重和压缩V后产生的数值误差，因此问题转化为如何低成本估计$\left\|\Delta V_i\right\|$？
对于Value token $V_i$：$R_i^V=\max \left(V_i\right)-\min \left(V_i\right)$，在相同位宽情况下range较大的$V_i$更难量化，因为有限的量化等级需要覆盖更大的数值范围。

原始数值与量化后数值的误差的平方就是平方误差，表示为$\left(\xi-c_i\right)^2$
定义$I_i$表示每个量化中心负责的一段区域，落在$I_i$的数映射到$c_i$量化中心
离散形式下，平均平方误差表示为Loss $\approx \frac{1}{N} \sum_{j=1}^N\left(x_j-Q\left(x_j\right)\right)^2$，其中$x_j$为原始值，$Q(x_j)$为量化后的代表值，$N$是数据数量。
针对不同情况（大多数集中在0附近、大多数集中在4.5附近）即使量化中心完全相同，两者的平均误差也会不同，用$p(\xi)$定义数值$\xi$出现的概率密度，$\left(\xi-c_i\right)^2 p(\xi)$综合表示该位置的量化误差和该位置出现可能性，则范围内的加权误差用积分表示为$\sum_{i=0}^{2^b-1} \int_{\xi \in I_i \bigcap[\min (\Xi), \max (\Xi)]}\left(\xi-c_i\right)^2 p(\xi) \mathrm{d} \xi$。
还需要考虑当前V Range向量范围，原始概率分布（正态分布）定义在$(-\infty,+\infty)$的范围内，落在当前范围$[a,b]$内的概率是$P(a \leq \xi \leq b)=\int_a^b p(\xi) d \xi$，所以还需要除以落在该范围内的总概率，最终得到数据落在当前观测范围内的总概率，总的期望条件量化误差。

因此对于两种量化方式，range越大，量化误差越大，通过两组实验方式验证range与转换损失之间的Pearson相关系数：
1.从 Llama-3.1-8B-Instruct 的 V Cache 中随机选取 1,000 个 token
2.从标准正态分布随机生成 1,000 个 32 维向量
结果说明range与转换损失具有很强的正相关性，但是仅将range作为重要性判断还是不够的，最后还是结合累计注意力来对V进行重要性判断。

==🔴计算指标的过程：==
HqeKV不使用全部的Query，只选择最近的$m$个Query，并计算Softmax，将token按大小$G$分块，取块内平均注意力，对最近$m$个Query的注意力进行累计得到每个块的$M_K$。V的range也按相同的块划分并取平均$\bar{R}_j^V=\frac{1}{G} \sum_{i \in \text { chunk } j} R_i^V$，最后$M_V(j)=M_K(j) \bar{R}_j^V$。
分配的最小单位不是单个标量，而是大小为$G$的chunk。
             
==🔴精度比例离线优化器：==
现在解决了重要性指标的定义和计算，还没有解决4bit、2bit和1bit各应该占多少的问题。
优化器只决定比例，不决定具体哪个块（需要得到的重要性排序决定）。
HqeKV采用离线TPE搜索自动寻找比例，定义：
$$
\begin{aligned}
& \delta_1=4 \text {-bit 比例 } \\
& \delta_2=2 \text {-bit 比例 } \\
& \delta_3=1 \text {-bit 比例 } \\
& \delta_4=\text { 淘汰比例 }
\end{aligned}
$$
用户指定目标平均位宽$B_{avg}$，其中淘汰相当于0bit，因此需要满足约束条件：
$$
\begin{aligned}
& 4 \delta_1+2 \delta_2+\delta_3=B_{\mathrm{avg}} \\
& \delta_1+\delta_2+\delta_3+\delta_4=1
\end{aligned}
$$
四个比例受到两个等式约束，所以只有两个自由度，这里选择1bit和淘汰比例作为直接搜索目标，进行TPE黑盒超参数优化方法。
普通随机搜索通过随机数设置每次随机测试一个比例且都互不相关，而TPE则先测试若干个比例，观察哪些比例效果较好，总结出好比例通常出现哪些区域，那么下一轮更多尝试该区域比例。
TPE先规定一个候选方案，在校准数据中实际运行一次全精度输出和候选方案输出，计算出压缩模型输出和全精度输出之间的交叉熵$L_c=\mathcal{L}\left(F, F_R\right)$。
如果只比较模型输出，优化器可能在校准数据上发现某些很激进的比例暂时表现不错，例如使用较多的1bit或淘汰，因此加入惩罚机制$L_{\mathrm{reg}}=\alpha \delta_3+\beta \delta_4$，则最终目标为$L=L_c+L_{\mathrm{reg}}$，优化器要找到总损失最小的比例，最终得到的比例决定各个优化bit对应的chunk百分比。

==🔴Decoding阶段策略：==
Prefill只在prompt中进行一次，decoding会持续生成新的token，所以KV Cache会不断增长。
HqeKV需要解决两个问题：
1.新产生的KV何时压缩
2.旧KV重要性发生变化后是否重新分配精度

HqeKV先保存新KV全精度，放入residual cache，更新注意力窗口（计算新的最近Query注意力）和V range（$R \leftarrow \operatorname{Update}\left(R, \max \left(V_{\text {new }}\right)-\min \left(V_{\text {new }}\right)\right)$），每累计$T$个token重新量化一次。
重新计算重要性后，旧token允许从高精度降到低精度，但不能从低精度恢复到高精度（保持不变），因为1bit数据已经损失了大量原始信息，不能恢复成准确的4bit，HqeKV采用单向压缩。
















