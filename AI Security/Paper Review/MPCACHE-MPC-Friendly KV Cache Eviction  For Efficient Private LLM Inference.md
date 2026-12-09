目的：如何在保证LLM生成质量和数据隐私的前提下，通过优化KV Cache的淘汰机制，降低基于安全多方计算（MPC）的LLM推理延迟和通信开销。

“安全多方计算下的LLM推理，通过优化KV Cache的淘汰机制实现”

如何判断KV Cache中哪些Token不重要，可以删除，哪些Token在当前生成任务中重要，需要保留并参与Attention计算。

传统云端LLM推理隐私问题：用户不希望将包含隐私信息的Prompt明文交给云服务商，同时云服务商不希望将模型参数暴露给用户。

Attention计算在MPC下通信开销很大：KV Cache随上下文长度增长，Attention需要处理的历史Token增长、Softmax，乘法，比较等操作在MPC下具有较高的计算成本、现有淘汰算法虽能够减少Attention计算量，但相似度计算，top-k排序等操作在MPC下代价很高，导致整体推理变慢。

针对KV Cache的优化方向有：1.量化 2.淘汰 3.动态选择 4.转移CPU 5.显存分配
本文涉及删除不重要历史Token和生成时选择部分历史Token参与Attention计算。

MPC近似相似度计算降低MPC计算开销，相邻Token聚类，降低筛选复杂度，相邻Transformer层共享KVCache选择索引减少重复选择开销

==🔴prefill是什么？==
prefill是提示词处理阶段，模型先处理整段输入prompt输入提示词，为各层建立KVCache，之后进入decoding阶段，逐个Token生成阶段，每生成一个新Token都会读取已有的KVCache。
假设Prompt被分成$T$个token：
$$
x_1, x_2, \ldots, x_T
$$
实际进入模型的内容通常还包括系统提示、对话历史和格式token；分词发生在prefill之前。
1.将token转换成初始向量：每个token先被转换成embedding，并加入位置信息：
$$
H^{(0)}=\left[h_1^{(0)}, h_2^{(0)}, \ldots, h_T^{(0)}\right]
$$
这里的$h_i^{(0)}$是第$i$个token的初始向量表示。
2.在每个Transformer层计算Q、K、V：对于第$l$层，模型根据层输入$H^{(l)}$计算：
$$
\begin{aligned}
& Q^{(l)}=H^{(l)} W_Q^{(l)} \\
& K^{(l)}=H^{(l)} W_K^{(l)} \\
& V^{(l)}=H^{(l)} W_V^{(l)}
\end{aligned}
$$
因此prompt中每一个token、每一层都会产生自己的Q\K\V。
3.对prompt计算因果注意力：每一层都会计算：
$$
A^{(l)}=\operatorname{Softmax}\left(\frac{Q^{(l)} K^{(l) \top}}{\sqrt{d_h}}+M\right)
$$
其中$M$是因果掩码，保证第$i$个token只能关注$x_1,...,x_i$不能看到后面的token。因为prompt的所有token 都已经给定，因此GPU可以用矩阵运算并行处理，prefill一次处理整段prompt，decoding每次只能有一个新token。
得到注意力权重后，再对Value加权$O^{(l)}=A^{(l)} V^{(l)}$，经过==🟡输出投影、残差连接、归一化和MLP==后形成下一层的输入$H^{(l+1)}$。
4.把每层的KV保存下来：如果有$L$层，缓存可以表示为$\left\{\left(K_{\text {cache }}^{(1)}, V_{\text {cache }}^{(1)}\right), \ldots,\left(K_{\text {cache }}^{(L)}, V_{\text {cache }}^{(L)}\right)\right\}$，考虑多头注意力，一个层的一个头的一个向量维度的缓存表示为：
$$
K_h=\left[\begin{array}{c}
k_{h, 1} \\
k_{h, 2} \\
\vdots \\
k_{h, T}
\end{array}\right], \quad V_h=\left[\begin{array}{c}
v_{h, 1} \\
v_{h, 2} \\
\vdots \\
v_{h, T}
\end{array}\right]
$$
$L$个层的KV Cache写成$\left[L, B, H_{\mathrm{KV}}, T, d_h\right]$的形式，分别表示Layer层、批大小、KV头数量、处理token数量和每个头的向量维度。
5.经过最后一层后，模型取prompt最后位置的隐藏状态$h_T^{(L)}$，通过语言模型输出层得到词表上的logits：$z=W_{\mathrm{LM}} h_T^{(L)}$，再由logits得到下一个token的概率分布：
$$
P\left(x_{T+1} \mid x_1, \ldots, x_T\right)=\operatorname{Softmax}(z)
$$
从该分布选择第一个回答token，prefill完成。

因此prefill主要完成了两个方面内容：
1.每一层、每个历史token的KV Cache
2.第一个回答token的概率分布或选择结果

==🔴选择历史Token的已有方法：==
固定模式——总保留预设的位置Token，选择过程简单，但难适应不同问题和上下文
静态方法——根据历史累计注意力分数做选择，运行较省，但在Token压缩比例高时易误删后续用到的Token
动态方法——每个解码步根据当前query重新选择，适应性强，但要反复计算三步骤
学习方法——通过训练学习出稀疏模式，依赖额外训练

==🔴稀疏注意力：==
稀疏是指虽然KVCache保存大量历史token，但当前或后续query只会把主要注意力放在少数token上，大量token的注意力分数很低。

==🔴Key、Query向量维度和注意力头的维度关系：==
输入token的隐藏向量维度通常记为$d_{model}$，多头注意力的头维度记为$d_{head}$，多头注意力中有：
$$
d_{\text {model }}=H \times d_{\text {head }}
$$
$H$表示多头注意力的头数量，若$d_{\text {model }}=4096, \quad H=32$，则$d_{\text {head }}=4096 / 32=128$，每个注意力头中的Query和Key都是128维向量，表示为$q_h, k_h \in \mathbb{R}^{128}$，且最后一个维度必须相同才能计算点积。
所以通常把Q、K在单个头内的向量维度都称为$d_{head}$。==🟡在GQA或MQA中，Query头数量可以多于KV头数量，但共享同一组K、V的Query头仍需与对应K的最后一维保持一致。==

## ==🟠MPCACHE：==
MPC下的LLM推理过程：客户端持有输入$X$，服务器持有模型权重$W$，双方通过MPC协议完成模型各层计算，贯穿Layer1、Layer2直至Layer L，最终的输出不需要把原始输入或权重直接交给对方。

transformer生成Token的花销主要体现在Attention、MLP和LayerNorm中，Attention计算当前Token的Query与历史KVCache的注意力分数、执行Softmax再对Value加权求和；MLP执行线性变换与激活；LayerNorm计算归一化；
Softmax涉及求最大值、指数和除法操作，在MPC中需要昂贵的安全计算，因此Attention占延迟和通信的最大份额。3PC相比2PC不代表多了一位提问用户，第三方是计算参与方，论文中2PC遵循BumbleBee，采用两方加法秘密分享，借助同态加密处理乘法中交叉项，3PC遵循PUMA，采用三方复制秘密分享。

长序列使得Attention变贵，如果减少参与注意力计算的历史Token数量，就能同时缩短矩阵计算和Softmax的输入长度。

现有方法集中于涉及MPC协议、MPC算子替换非线性、修改模型架构等工作，仍存在需要微调或重新训练、修改后模型不可直接应用于LLM等局限性。因此使用明文推理中KVCache的淘汰或稀疏注意力机制，保留少数重要历史Token，使当前Token不必关注全部历史。
问题是明文环境下虽然减少了KVCache内存和注意力计算数量，却没有考虑“选择Token”这一过程产生的额外开销，动态的KVCache选择过程会带来Token Gathering、Top-k和相似性计算等操作，总延迟和总通信量反而超过了基线，节省的Attention成本会被抵消。

==🔴目标：==1.减少Attention和Token数量 2.不能粗暴删除可能有用的Token（纯静态淘汰虽然便宜，但如果压缩比例较高，可能永久删除之后会被某些Query再次利用，因此又需要一定的动态、query-aware选择） 3.动态选择必须对MPC友好，动态方法一般需要相似度计算、Top-k和Token gathering昂贵操作，因此不能简单复用明文方法，需要降低选择过程的密码计算成本。

论文基于三个观察展开：
1.长序列的注意力图通常是稀疏的，虽然KVCache保存了大量历史Token，但并不是所有Token都持续获得高注意力，一部分历史Token对后续生成没有贡献——可以在早期一次性删除总体不重要的Token，静态删除其KVCache，只进行一次重要性判断，而不是每个解码步骤都重新排序，避免重复MPC选择开销（Look-once static eviction）
2.注意力具有token-wise locality性质，位置相近或具有局部关联的token表现出可利用的局部性——因此不要把每个token都独立地作为候选项做动态相似度、排序和gathering，而是把token组织成cluster处理，论文执行分层KVCache聚类。
3.相邻Transformer层具有相似的注意力模式，相邻层关注的token大体相似，没有必要让每一层都重新做一遍选择工作，论文提出跨层共享选择索引，让若干相邻层共享一次KVCache的选择结果，用少量选择计算服务多个层。

本质就是减少token间、layer间重复的相似度计算、top-k和gathering昂贵操作数量，显然需要处理共享程度、效率和模型效果之间的权衡。
整体逻辑：全量KVCache——静态删除长期不重要部分——剩余部分分层聚类——每个decoder步按query动态选择少量cluster——相邻层复用选择索引——完成少量KVCache进入attention和softmax的目标

通用流程为：
$$
\begin{aligned}
\operatorname{sim} & =\operatorname{Sim}(q, K) \\
i d x & =\operatorname{topk}(\operatorname{sim}, k) \\
K^{\prime}, V^{\prime} & =K[\text { idx }], V[\text { idx }] \\
O & =\operatorname{Softmax}\left(\frac{q K^{\prime \top}}{\sqrt{d}}\right) V^{\prime}
\end{aligned}
$$
注意力计算复杂度从$O(T d)$ 降到 $O(k d)$，总开销可能会被抵消掉。

静态淘汰从不同Layer不同Head中做$f\left(q_i, k_j\right)$的token选择操作，分为IA、UIA和IC三种token，Figure 2中纵轴表示不同token的query，横轴表示不同token的key，基于设定的观察窗口（以最近生成的token为边界），分类token。
全部历史Token=IA+UIA+IC，某个解码步参与attention的KVCache近似为：
$$
K^{\prime}=K_{\mathrm{IA}} \cup \operatorname{Select}\left(q, K_{\mathrm{IC}}\right)
$$

==🔴宏观工作流程：==全部历史KV——静态删除UIA（剩余IA+IC）——对IC分组并动态选择（IA+少量相关的IC cluster）——相邻Transformer层复用选择索引——以更少的MPC操作完成稀疏注意力

MPCACHE的总体设计：Prefill静态淘汰+Decoding动态选择

==🔴Look-once淘汰算法：==
静态淘汰需要找到UIA token，模型在prefill阶段已经产生注意力图：$A=\operatorname{Softmax}\left(\frac{Q K^{\top}}{\sqrt{d}}\right)$，对于一个历史token $j$，可以把后续query对它的注意力分数相加求和$S_j=\sum_i A_{i, j}$，如果和较大说明后续token会关注它，也可能属于IC，但如果和较小则一定输入UIA。

论文中不使用整个注意力图中的所有Query行，而是只累加prompt最后20%产生的注意力分数，原因是靠后的Query可以关注大部分前缀，能反映前面历史token对后续生成的潜在价值。
静态淘汰只需要一次top-k排序，注意力图是prefill计算的一部分，对得到的秘密共享注意力分数做累加，通常可由各参与方在自己本地完成，不需要新增通信。

==🔴动态KV Cache选择：==
解决两个问题：
1.如何较低成本衡量一个cluster与当前query的相关性？
2.如何构造cluster，在效率和准确性之间取得平衡？

==🔵定义cluster与query相似度近似：==
以最大点积定义cluster的重要性，当前$q \in \mathbb{R}^{1 \times d}$，一个cluster含$s$个key($K_c \in \mathbb{R}^{s \times d}$)，cluster相似度定义为$Sim(q,K_c)=\max _{k \in K_c} q \cdot k$，只要cluster中有一个token与当前query高度相关，就认为该cluster重要。

使用点积计算的上界结果，即：
$$
\operatorname{Sim}\left(\mathbf{q}, \mathbf{K}_c\right)=\max _{\mathbf{k} \in \mathbf{K}_c} \mathbf{q} \cdot \mathbf{k}=\max _{\mathbf{k} \in \mathbf{K}_c} \sum_{i=0}^{d-1} \mathbf{q}_i \mathbf{k}_i \leq \sum_{i=0}^{d-1} \max _{\mathbf{k} \in \mathbf{K}_c} \mathbf{q}_i \mathbf{k}_i .
$$
前面要求同一个key $k$在全部维度上形成点积，上界允许每个维度都从cluster中选择点积结果max的key分量，所以右边总会是近似的最大值。
考虑$q_i$可能是负数，因此需要分别设定两个向量表示key $k$的最大值和最小值，$r_i^{\max }=\max _{k \in K_c} k_i$得到key中最大值的向量序列$r^{\max }=\left[r_0^{\max }, \ldots, r_{d-1}^{\max }\right]$，同理得到最小值的向量序列。上界的计算分为：
$$
\max _{k \in K_c} q_i k_i= \begin{cases}q_i r_i^{\max }, & q_i \geq 0 \\ q_i r_i^{\min }, & q_i<0\end{cases}
$$
这样的计算过程表示为$\max \left(q_i r_i^{\max }, q_i r_i^{\min }\right)$，于是$Sim$的值描述成：
$$
\operatorname{Sim}\left(q, K_c\right) \leq \sum_{i=0}^{d-1} \max \left(q_i r_i^{\max }, q_i r_i^{\min }\right)
$$
对于两个最值序列仅在cluster建立时计算一次即可，但在每个query到来时，仍需对每个cluster、每个维度计算$q_i r_i^{\max }, q_i r_i^{\min }$,再进行一次秘密max比较协议，乘法和max操作的数量级相当于$O(LCd)$

为了消除安全max，使用权重$\alpha$来做线性近似$\operatorname{Sim}\left(q, K_c\right) \approx \sum_{i=0}^{d-1}\left[\alpha q_i r_i^{\max }+(1-\alpha) q_i r_i^{\min }\right]$混合最大和最小边界。提取公因式$q_i$得到代表向量$\tilde{r}_c=\alpha r_c^{\max }+(1-\alpha) r_c^{\min }$，解码时只需要计算$\operatorname{Sim}\left(q, K_c\right) \approx q \cdot \tilde{r}_c$。处理后不需要在每个维度都做两次query乘法，只需要提前计算cluster的代表向量表示即可，解码只需要一次乘法，同时消除了安全max。

此时并不是严格上界了，而是一种经验近似，实验选择参数$\alpha = 0.6$.

==🔵相邻token组成cluster：==
cluster规模越大，数量则越少，选择也会更快，较大的cluster可能同时包含重要和不重要的token，导致当cluster淘汰时，重要token丢失。

因此采用从粗到细的分层cluster选择和区分——先把相邻token组成较大的cluster，计算cluster的重要性并快速淘汰明显不重要的大块，只对粗粒度中保留下来的候选区域继续细分，在细粒度层中再次选择，最终得到较小的token或cluster集合。

==🔴跨层索引共享：==
相邻transformer层选出的Top-k token高度重合，因此没有必要每一层都独立执行Sim+Top-k操作，两个相邻层共享选择索引，这里共享的是token（cluster）的位置，而不是跨层共享K、V数值或注意力输出

## ==🟠Evaluation：==
测试模型主要有LLaMA-2、LongChat-7B-V1.5-32K、LLaMA-3.1-8B-Instruct。分别检验长上下文效果、模型规模扩展性和MPC系统效率。

数据集：
1.LongBench：长上下文综合基准，覆盖了长文档问答、多文档推理、长文本摘要、长下文学习和信息检索。不同子任务使用的指标不同，因此表格中的分数不能跨任务进行比较。

NarrativeQA：长篇叙事文本问答数据集，输入通常是小说等剧本长文本，模型根据整篇叙事内容生成关于故事内容问题的答案。对KV Cache淘汰有难度，因为答案无法只通过最近token得到。主要指标为F1。
Qasper：面向科学论文的问答数据集，输入为一篇较长的学术论文和一个针对论文的问题，模型需要从不同章节中定位答案，信息通常集中在论文的某一段，模型要在很长的输入中准确找到位置，主要指标为F1。

比较的基线包括Streaming LLM（固定保留开头和最近token）、H2O（根据历史重要性静态删除）、SnapKV（在prefill阶段静态压缩）、InfLLM（以block为单位动态选择）、LongCache（每个解码步根据query-key余弦相似度动态选择）等。

模型效果实验和MPC安全效率实验是分开进行的，模型效果实验在A100、完整的7B\8B\13B模型上进行，而MPC延迟和通信量实验在SecretFlow SPU、PUMA的3PC协议、5220R CPU以及embedding dimension 1024上进行的，模型质量来自完整的GPU实验，MPC加速数据来自缩小维度后的安全计算实验。

## ==🟠Cited：==
1.SoK: Private Transformer Inference Across Systems, Models, and Cryptography
将MPCACHE、Cachemir归入隐私条件下的动态执行，指出MPCACHE静态淘汰是一次性的，不能随着后续上下文变化重新判断早期token重要性。
2.Towards Efficient Privacy-Preserving Machine Learning: A Systematic Review from Protocol, Model, and System Perspectives
称MPCACHE是首个将KV Cache淘汰与MPC友好优化结合的工作，归类为基于秘密共享、OT，在SecretFlow上实现的KV Cache压缩方法，局限是采用半诚实威胁模型的系统。
3.Trustworthy and Controllable Professional Knowledge Utilization in Large Language Models with TEE-GPU Execution
指出MPC需要多轮交互，成本随模型规模和生成长度增长，不适合高吞吐、低延迟的逐token解码。现有的MPC一般保护一次整体的联合计算，不擅长生命周期边界、撤销机制和细粒度访问，因此作者采用TEE-GPU与LoRA隔离（适用目标不同暴露出的系统局限性）

没有引文论文明确指出MPCACHE存在明确的准确率、模型性能等方面的不足，主要讨论点在：
1.MPCACHE建立在交互式MPC上，通信量、网络延迟和客户端在线要求存在
2.采用半诚实威胁模型，不覆盖恶意攻击方
3.静态淘汰不可恢复，而动态选择、top-k、比较和隐私索引操作较昂贵
4.MPCACHE是向MPC Attention成本的优化方法，距离私有LLM服务系统集成和部署有差距
