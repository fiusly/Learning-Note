MHA多头注意力机制场景下对大的语义空间进行了语义空间划分，划分为针对不同语义方面的语义子空间，以此来更好的让token关注各个方面词语的关系。
引入了KVCache概念，针对MHA多头注意力会出现多层注意力下缓存了多个KV资源，每个head都需要对token查询操作使用到的KV进行缓存操作。

从三个层次细化KVCache的优化方法，包括Token-level-Optimization、Model-level-Optimization和System-level-Optimization三个方面。

==🔴LLM推理效率综述：==
LLM Efficiency Survey从不同层面研究如何提高LLM的推理效率，包括Data-level、Model-level和System-level三个层面，整体的角度关注LLM推理效率，
现有的优化方式大多从LLM整体效率出发，对KVCache管理技术不够覆盖集中，同时缺少不同KVCache优化方法之间的比较，缺少文本和多模态场景下的整合评测。

==🔴KV Cache的内存量：==
$$
M \approx L \times B \times H_{K V} \times T \times\left(d_K+d_V\right) \times \frac{b}{8}
$$
KV Cache的batch size指的是模型同时处理的请求\序列数量，例如模型一次并行生成4段文本，则$B=4$每段文本都有自己独立的上下文，因此都需要保存一份KV Cache，其他条件相同时，单条请求的KV Cache占2GB时，同时处理4条请求理论占8GB。
实际服务中不同请求的上下文长度可能不同，系统通常按各请求的实际token数分配KV Cache，而不是简单按最长序列填满整个batch。
## ==🟠**Token-level：**==
Token-level不需要对所有方法按逐token操作，也包括block、cluster、head-wise和layer-wise方法，优化对象是推理过程中产生的KV状态，而不是修改整个模型架构或调度系统。

KV Cache Selection：


==🔵KV Cache Budget Allocation：==
KV Cache Selection主要解决具体要保留哪些token，根据token重要性区分
Budget Allocation解决的是每层、每个head可以保留多少个token
若KV Cache Budget总预算为10000个KV slot：
$$
\sum_{l, h} B_{l, h}=10,000
$$
则Allocation决定$B_{l, h}$可以为多少后，Selection等选择算法再决定$B_{l, h}$个位置具体由哪些token占用，$B_{l, h}$表示第$l$层第$h$个KV head可以缓存多少个token，预算分配$\sum_{l=1}^L \sum_{h=1}^{H_{K V}} B_{l, h} \leq C$。

完整过程是：总预算——层预算——head预算——选择具体token——真正压缩KV
预算分配需要关注的信号：
1.Attention保留了多少注意力质量，某个head对历史token $a_1, a_2, \ldots, a_T$计算注意力，有$\sum_i a_i=1$对注意力从高到低排序，有的head仅少量token就覆盖了95%attention mass，有的head需要大量token才能覆盖，从而设计分配预算策略
2.Attention分散程度，计算注意力熵$H(a)=-\sum_i a_i \log a_i$，低熵表示注意力集中在少量token上，对应较小预算，高熵表示注意力分散，对应较大预算。
3.输出扰动，计算删除集合$D$中的token后，直接损失近似为$\Delta o \approx \sum_{i \in D} a_i v_i$，可以得到一个上界$\|\Delta o\| \leq \sum_{i \in D} a_i\left\|v_i\right\|$，考虑attention head后面的输出投影使用$s_i=a_i\left\|v_i W_O\right\|$作为token的重要性，两个token可能有相同的atten  v’tion weight，但其中一个Value的幅度或方向对输出影响更大，因此不能被同等对待。
4.有些head承担远距离信息检索，判断retrieval head的方法包括是否关注远位置、是否关注token之前出现的同一token等，通过对head分类来为不同head分配预算，而不是单纯按注意力分数分配
5.输入相关性，同一个head在不同输入上的需求不同，对于摘要任务关注覆盖全文，Needle检索只关注少量远程关键token，代码补全依赖局部窗口和远程变量定义，多轮对话重新访问很早的约束，考虑当前输入的注意力分布，重要token是否长期稳定，当前任务类型等（input-specific或request-specific allocation）

Budget Allocation：
对于金字塔形静态分配方法，只需要执行：逐元素算数、求和归一、上下限约束
自适应分配需要考虑attention的分布，

1.获得每个KV head中各token的重要性分数，可以用Attention计算，使用$W$个Query组成观察窗口，执行Softmax得到Attention权重，最后对窗口中的Query head聚合得到token importance 
2.计算注意力分布情况，计算熵/重要性累计计算（保留90%的attention mass理论需要的token预算）/构造包含Value的重要性估计
3.得到每个Layer/Head对缓存空间的需求后计算预算分配，根据每个重要性权重分配/贪心边际收益分配（边际收益为再分配一个token位置的收益变化量，优先将缓存分配个收益最大的head）

执行流程：
1.计算Query与Key的点积，得到各个token的attention score
2.获得分数后对多个Query权重进行聚合
3.sorting将分数从高到低排列
4.cumulative sum计算保留前n个token时累计保留的信息量
5.找出达到目标信息量所需要的最小token数

KV Merging：
1.相似度计算，例如计算两个Key之间的余弦相似度（计算范数、归一化后计算点积）
2.得到相似度矩阵，对于token$i$选择最相似的候选token，涉及Argmax、阈值判断、组映射
3.计算融合权重（根据历史attention重要性、距离计算）后进行KV融合
4.更新实际的KV Cache

主要方向分为：相似度驱动融合、聚类驱动融合、注意力驱动融合、学习式（隐藏状态特征计算，合并决策预测）、跨层合并

KV Quantization：
将选定的KV数据统一转换为固定的低比特精度，原始KV Cache分组——统计归约——量化参数计算——缩放取整和截断——压缩存入存储单元

固定精度量化：
1.确定哪些数据共享Scale和Zero Point（分token、Chanel、整个tensor）
2.确定分组后统计各组的浮点值范围，对于非对称均匀量化，scale可以定义为原始最大值与最小值差值与目标浮点整数范围差值的比值，零点偏移也通过round计算
3.缩放取整截断，将浮点数映射到目标刻度，连续浮点值变为离散整数，截断确保处于目标范围。
4.位打包，例如两个4bit数值打包到一个8bit字节中，涉及按位与、按位或、位移、类型转换等

混合精度量化：
不同 Token、Head、Layer 或 Channel 对量化误差的敏感程度不同，因此可以按照token重要性使用不同的存储精度
1.token importance计算，按照attention分数、KV范数、量化误差等指标判断哪些数据需要保留较高精度，sorting/top-k排序与阈值比较生成高精度和低精度分组标记
2.对需要按精度分开存储的数据生成紧凑索引和存储偏移
3.接续前面的固定精度量化操作

离群值对量化scale范围的计算会产生很大的影响，处理方法为识别离群值单独量化、旋转变换将离群值分散到多个维度。
1.通过阈值比较确定离群值标记，原始数据可以划分为量化的主要数据和单独保存的离群值（$X=X_{\mathrm{dense}}+X_{\mathrm{outlier}}$），需要计算离群值的索引，最后在计算时补偿离群值的注意力贡献
2.旋转离群值分布使用正交变换，让原本集中在少量通道的极端数值分散开，使量化更容易

主要流程为：最值归约——量化参数计算——缩放——取整——截断——位打包
读取时：位解包——反量化——注意力计算

KV Cache Low-rank Decomposition：
1.奇异值分解主要涉及求解奇异值与低秩方向，先将KV按不同形式组织成适合矩阵分解的形式，求出矩阵的特征值或奇异值
2.奇异值排列确定保留分量，找到达到目标保留率的最小秩
3.保存低秩表示，而不是完整KV
涉及矩阵形状转置、矩阵乘法、特征值/奇异值分解、排序（奇异值从大到小选择优先保留的分量）、保留前r个奇异值及向量、KV映射

张量分解将大型矩阵表示为多个小型张量，SVD通过分解成三个奇异方向再通过低秩截断得到两个低秩矩阵，张量分解MPO将行列索引拆开，例如$K\in\mathbb R^{16\times16}$分解成$\mathcal K\in\mathbb R^{4\times4\times4\times4}$从二维矩阵分解为四阶张量，重新解释原始数据的索引方式。
MPO计算流程：$K\rightarrow\mathcal K\rightarrow G^{(1)},G^{(2)},\ldots,G^{(n)}$

因此涉及张量重塑维度重排、矩阵分解、秩截断（控制各个局部张量保留多少信息）、按索引对局部张量执行乘法和归约，构造原始矩阵的近似表示。