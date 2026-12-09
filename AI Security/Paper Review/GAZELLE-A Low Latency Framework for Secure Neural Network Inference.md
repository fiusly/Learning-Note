**目的：满足双端隐私保护要求（服务端不需要客户端输入，客户端不需要服务端模型），并降低神经网络推理的计算开销，支持CNN非线性激活函数（核心优化针对Conv、FC、ReLU和MaxPool，对于含有指数、除法、平方根或复杂非线性关系的激活函数，无法套用GAZELLE优化方案**）。
1.双端隐私保护
2.降低神经网络推理开销
3.支持CNN非线性激活函数

**为什么要设置这样的隐私保护？**
带标签的数据集进行训练，获得模型参数$\theta$；给模型一张初始图像，模型输出预测结果。若计划将模型商业使用：A允许用户下载使用，则用户可完成本地推理，无法获利，且可能泄露训练数据。B云端提供服务，虽然保护了模型参数，但无法保护用户输入。

## ==**GC构造电路与完全同态加密FHE：**==
密码学中的构造电路GC指的是将计算任务表示为由逻辑门组成的数学结构，再通过软件执行运算。
eg.一个比较操作：
$$
f(x)= \begin{cases}1, & x>5 \\ 0, & x \leq 5\end{cases}
$$
在FHE中，服务器不知道$x$的具体数值，仅持有$Enc(x)$无法直接执行比较操作，需要转换成密文上计算的算术电路，通过复杂的密码学算法在CPU或GPU上执行，而不是真实的AND、XOR门硬件。
要计算$a \wedge b$，普通硬件中一个AND门即可完成，但在FHE中，$a \wedge b = \operatorname{Enc}(a) \otimes \operatorname{Enc}(b)$，可以构造这些逻辑门的加密版本，但涉及高维多项式运算、模运算和噪声处理，密文乘法会导致结构变大，可能需要通过重线性化进行缩放处理。

| 类型   | 支持的计算能力           | 支持的主要运算        |
| ---- | ----------------- | -------------- |
| FHE  | 理论上支持任意可计算函数的密文计算 | 加法、乘法、任意深度计算   |
| LHE  | 支持预先限定乘法深度的计算     | 加法、乘法、有限深度计算   |
| AHE  | 支持密文加法和明文常数乘法     | 密文加法、明文常数乘法    |
| PAHE | 将多个数字打包，并行计算      | SIMD加法、明文逐元素乘法 |
AHE不具备执行非线性计算，但FHE理论上是支持的（FHE能够通过运算构造复杂函数），整体成本很高。

GC与FHE不同的地方在于GC不是在同态密文上执行算术运算，而是先表示成布尔电路，再运用密码学协议安全求值。GC使用安全份额，$x=x_0 + x_1$，客户端有$x_0$，服务器有$x_1$，GC不直接计算明文，而是计算随机标签（秘密输入的每一比特映射成随机标签，**通过OT保证一方只获得自己秘密对应的标签，不能同时获得两个标签，另一方不知道该方选择的标签是哪一个**），标签只是随机字符串，即使服务器在电路求值时使用了标签，也无法仅凭标签恢复秘密输入的值。

**混淆标签方案中，服务器只拿到了两个随机字符串，并不知道代表0还是1，是如何进行运算的？**
例如进行AND门的输出，电路构造方已经提前将AND门的四种计算结果加密存放到表里，服务器只需要两个输入标签，解开正确表项即可，表项格式为：
$$
K_a^0, K_b^0 \quad \operatorname{Enc}_{K_a^0, K_b^0}\left(K_c^0\right)
$$
假设客户端是电路构造方，服务器是电路求值方，客户端将四条记录打乱顺序发给服务器：
$$
\operatorname{Dec}_{K_a^1, K_b^0}\left(\operatorname{Enc}_{K_a^1, K_b^0}\left(K_c^0\right)\right)=K_c^0
$$
正确性由客户端提前编码在加密真值表中，而不是服务器通过理解标签含义来保证。

GC的安全性依赖混淆标签方案、OT安全性以及威胁模型（半诚实参与方：双方遵守协议，但可能尝试从收到的信息中进行推断）。

## **==对称密码、公钥密码与2PC：==**
AES和SHA能够提高2PC的效率，相比公钥密码运算，单次的对称密码运算更加高效。混淆电路GC中要为逻辑门生成和处理加密标签，采用AES和SHA保护标签，可以让GC以相对较低的成本执行大量布尔门。

相比公钥密码依赖大数模运算和数学难题，对称密码计算只需要位运算和查表操作，成本低很多。

回到GC中，GC确实需要OT为秘密共享生成标签，且传统OT使用公钥密码学，计算成本较高，但现代GC通过OT Extension降低了传统OT的开销。
假设1000个秘密输入比特要获取随机标签，先执行少量的传统OT（128 times，使用公钥密码学），再通过AES、哈希等高效对称密码学操作扩展生成1000次OT。

GC的成本主要来自OT Extension（公钥密码运算成本）、混淆电路传输过程（“电路构造方”向“电路求值方”传输加密记录表），所以大电路会产生大量通信开销。
引入到GAZELLE中，神经网络中的不同运算需要的布尔电路差异很大，例如：
$$
y=W x+b
$$
矩阵乘法包含了大量乘法和加法，转换为布尔电路就需要更多的混淆门表实现。相比之下，ReLU只涉及符号判断和条件选择，使用GC进行非线性激活函数更合适。

## ==**其他方法：**==
**完全同态加密FHE：**
=={b}CryptoNets基本思想==——客户端加密输入，服务端在密文中完成神经网络加密推理，最后由客户端解密结果，=={g}完全依赖于同态加密HE方法==。
A：CryptoNets为了适应同态计算，将激活函数ReLU替换为平方函数$f(x) = x^2$，改变了神经网络原有结构，需要重新训练适配的神经网络，影响模型精度。且在同态密文乘法中，随着深度增加，计算和噪声管理成本激增。
B：神经网络层数增加，密文乘法会带来噪声增长和计算开销，针对MNIST实验，CrypyoNets的一次推理时间耗时达到了297.5s。

**安全两方计算2PC：**
GC采用加密布尔电路，引入随机标签，对于固定的布尔电路，通常不需要为每一层逻辑门进行一次双方通信。GMW协议将每个秘密拆成XOR秘密共享，对于XOR门可以本地直接计算，但对于AND门需要双方通信交互，引入OT、乘法三元组等机制计算AND门。

=={b}DeepSecure基本思想==——混淆电路保护神经网络推理，支持常见的非线性函数，可以计算非线性激活函数，但不适合高效执行大规模的卷积和矩阵乘法运算。
对于神经网络层的完整计算：
$$
y=\operatorname{ReLU}(W x+b)
$$
DeepSecure将整个计算过程转换成布尔电路，将计算量很大的线性层也交给GC处理，但是减少了需要进入电路的数据运算，优化了每个神经网络运算对应的布尔电路。
A.DeepSecure调整数据的特征网络，基于数据子空间投影降维，GC从一开始不需要处理那么多输入维度的数据。DeepSecure认为神经网络存在参数冗余，设定权重阈值，低于阈值的连接被剪枝，需要的乘法数量减少，在GC生成电路之前就完成了剪枝处理。
B.因为XOR门的GC处理成本很低，而其他门则需要生成和传输混淆表，因此DeepSecure追求的不是逻辑门总数最少，而是追求非XOR门的最小数量：
$$
\min N_{\text {non-XOR }}
$$
$$
\text { 原始神经网络 } \xrightarrow{\text { 数据投影、剪枝 }} \text { 简化网络 } \xrightarrow{\text { 优化布尔电路 }} \text { GC 推理 }
$$

**为什么AND门的GC处理成本较高，而XOR门的成本很低？**
AND门的逻辑真值表可以复用，但对应的加密真值表不能直接复用，每个AND门链接的电线不同，则标签也不相同，所以神经网络中的AND门通信成本很高。
==Free-XOR：==不再独立生成每个电线的两个随即标签，整个GC电路的XOR门都使用同一个随机全局变量$\Delta$，但不是每条电线的标签与逻辑值的对应关系都相同。且满足：
$$
K_w^1=K_w^0 \oplus \Delta
$$
求值过程中，求值方就不需要任何XOR门的加密真值表了。

| 成本    | XOR门    | AND门     |
| ----- | ------- | -------- |
| 加密真值表 | F       | T        |
| 通信量   | 0       | 32Byte   |
| 求值计算  | 一次标签XOR | 密码学哈希\加密 |
| 交互    | 不需要交互   | 需要传输混淆表  |

**构造方只能得到与自己真实输入对应的那个标签，那么OT 如何保证求值方得到正确标签？**
1-out-of-2 OT：
构造方为OT发送方——$\begin{aligned} & K_b^0=1010 \\ & K_b^1=1101\end{aligned}$，求值方为OT接受方，持有私有输入$b == 1$。如果求值方选择$b == 1$，就得到$K_b^1$，保证了构造方不知道求值方选择，求值方也无法同时获得两个标签，也不知道其他标签与逻辑值的关系，包括中间运算的中间标签。


=={b}SecureML基本思想==——研究两个服务器协作场景，秘密共享方法将私有数据分配给两个互不串通的服务器，使多个数据再在不公开的情况下训练模型（多服务器共同训练模型）。
SecureML在神经网络推理过程中，对加法$z=\left(x_0+y_0\right)+\left(x_1+y_1\right)$整个过程不需要通信，而针对乘法中的$x_0 y_1, x_1 y_0$涉及双方的秘密份额，使用“==乘法三元组==”方案实现：
A.**==乘法三元组：==**$P_0$服务器有$x=5$，$P_1$服务器有$y=4$，要计算$xy=20$的值。提前准备并秘密共享一个三元组$[a=2, b=3, c=ab=6]$，两方服务器计算份额差值并公开：
$$
\begin{aligned}
&d=x-a=5-2=3\\
&e=y-b=4-3=1
\end{aligned}
$$
恢复出乘积的秘密共享$x y=c+a e+b d+d e$，双方可以利用自己的份额计算：
$$
\begin{gathered}
z_0=c_0+e a_0+d b_0+d e \\
z_1=c_1+e a_1+d b_1
\end{gathered}
$$
这样得到的是双方的秘密共享份额，而不是直接公开乘积结果。
如果权重和输入都以秘密共享的形式保存，那么神经网络每次乘法都需要安全乘法协议。
B.SecureML使用安全比较协议，ReLU基于GC实现，随机标签同样需要构造加密真值表，对于==加法的加密真值表==，不需要构造一个所有整数加法结果的表，而是针对数据的比特位数构造半加器，由多个XOR、AND和OR门组成，因此转化为构建这三个门的加密真值表即可。Sigmoid基于分段线性近似实现，Square基于三元组秘密共享乘法实现。


=={b}MiniONN基本思想==——将普通训练好的神经网络转化为能够隐私推理的神经网络。
A.同态加密生成与真实输入无关的辅助数据，对于某一层神经网络的线性层，有$Wx = W(x_C + x_S)$，其中$Wx_S$可以本地计算，$Wx_C$服务器知道$W$，客户端知道$x_C$，则需要安全协议，针对单个神经元$y = wx$利用==点积三元组==实现：
=={g}离线阶段==生成随机点积：
1.服务器有权重$w$。
2.客服端随机生成一个$r$。
3.双方希望获得$wr$的秘密分享。
客户端同态加密$Enc(r)$发送给服务器，利用==加法同态加密AHE==的性质“密文支持与明文常数相乘”，得到$Enc(r) \times w = Enc(wr)$，服务器生成掩码$s$，计算得到$Enc(wr - s)$并发送给客户端。客户端解密得到$t = wr - s$，则$w r=t+s(\bmod q)$，两方分别持有$r$、$t$和$w$、$s$，完成标量化。
=={g}在线阶段==客户端希望得到推理输出$wx$，已有随机数$r$，计算差值份额$d=x-r \quad(\bmod q)$并发送给服务器计算$wd = wx - wr$，则客户端构造$y_C = t$，服务器构造$y_S = wd + s$，相加即可得到$wx$，完成了安全乘法，结果仍保持秘密分享形式（$y_C$和$y_S$）。

B.针对非线性函数，采用==GC进行处理==，包括秘密分享、符号补码转化、输入电线布置、布尔逻辑门、全加器等流程。最终输出仍要保持秘密分享，对ReLU输出加入随机掩码，服务器选择掩码$r$，客户端输出为$h_C = h - r$，服务器保留$h_S = r$，作为下一层的输入。
对于其他非线性神经网络，MaxPool、Sigmoid和Tanh包含比较选择、指数和除法等操作，不适合用简单的秘密分享计算，MiniONN使用==分段多项式近似==处理非线性函数，降低计算成本。针对Sigmoid函数，涉及到指数、加法和除法，将Sigmoid近似为：
$$
\widetilde{\sigma}(x)= \begin{cases}P_1(x), & x<\gamma_1 \\ P_2(x), & \gamma_1 \leq x<\gamma_2 \\ P_3(x), & x \geq \gamma_2\end{cases}
$$
不仅要计算多项式，还要在不泄露输入的情况下判断输入处在哪个区间。线性层计算输出保留秘密分享形式$x=x_C+x_S \quad(\bmod q)$，要计算$y=\widetilde{\sigma}(x)$，需通过安全协议GC，计算秘密条件布尔值：
$$
b_i=\left[x \geq \gamma_i\right]
$$
转化成秘密选择位，只有一个选择位为1，得到$y=\sum_{i=1}^m s_i P_i(x)$，双方可以执行本地线性计算，将常数项分配到一方份额中即可。

C.MiniONN使用==SIMD打包技术==，原本需要分别加密、分别计算的数字可以打包到一起，通过一次同态运算同时处理，减少加密次数和计算开销。
某个神经元需要计算$y=w_1 x_1+w_2 x_2+w_3 x_3+w_4 x_4$，客户端持有$x_1, x_2, x_3, x_4$，服务器持有$w_1,w_2,w_3,w_4$，MiniONN在离线阶段生成随机向量$r=(r_1,r_2,r_3,r_4)$，SIMD允许把多个数放入一个密文的不同槽位Slot，服务器执行一次打包的密文与向量乘法$C^{\prime}=C \odot[6,7,8,9]$，逐槽乘法。
SIMD减少的不是数学上的乘法数量，而是执行乘法所需要的昂贵密文运算次数，共享了一套密文结构和计算过程。


## ==GAZELLE:==
1.HE适合低乘法深度、大规模线性计算；GC适合比较和非线性函数。
2.自同构远比SIMD加法和标量乘法昂贵，因此专门设计减少自同构的矩阵乘法和卷积算法。
3.即使线性层和非线性层分别很快，如果HE与GC之间的转换很昂贵，整体性能仍然可能受到限制。

卷积层包含的乘法次数极多，对于$32\times32\times3$的输入，卷积核为$3\times3$，输出通道为16，步幅为1的Valid卷积，输出尺寸为$30\times30\times16$，乘法次数为$30\times30\times16\times3\times3\times3=388800$次乘法。
全连接层$v_o=W v_i+b$，其中$W \in \mathbb{R}^{n_o \times n_i}$，则有$n_i \times n_0$次乘法，全连接层要连接所有输入，所以乘法次数同样极多，且随数量增长呈平方趋势。
对于同态加密，输入为密文，但在服务器中模型权重可作为明文参与乘法运算，不需要密文乘密文昂贵操作，采用打包同态线性运算SIMD等降低线性层的安全计算成本。

针对ReLU和MaxPool的布尔电路，大致可用比较+选择的方法实现，且增长为线性。

GAZELLE不能完全隐藏CNN架构，但相比MiniONN，GAZELLE 不仅隐藏模型权重，还能隐藏卷积核大小、步幅，以及某一层究竟是卷积层还是全连接层。=={r}所以相比MiniONN，GAZELLE的贡献：==
1.让卷积和矩阵乘法执行更快，减少了密文自同构操作，优化了HE到GC的切换。
2.尽可能减少了对CNN模型架构信息的泄露。

==PAHE：==
SIMD加法、SIMD标量乘法和槽位自同构。GAZELLE不需要使用密文与密文之间的同态乘法，避免昂贵的密文乘法和噪声增长。
GAZELLE规定了槽位数量、明文密文模数和高斯分布噪声标准差，给出了评判隐私安全的标准。同态计算会影响密文内部的噪声，确保噪声不会大到影响正常解密。

SIMDAdd的计算成本$n \cdot \operatorname{Cost} A d d(q)$，噪声$\eta_{u+v} \leq \eta_u+\eta_v$；SIMDScMult的计算成本$n \cdot$ CostMult $(q)$，噪声$\eta_{\text {mult }} \cdot \eta_u$，其中$\eta_{\text {mult }} \approx\|v\|_{\infty}^{\prime} \sqrt{n}$，明文的数值越大，噪声增长越严重。槽位中的数据并不是0/1，打包明文slot在加密算法内部会被编码成多项式，在底层多项式表示中可能产生较大的系数，而$\|v\|_{\infty}^{\prime}=\max _i\left|a_i\right|$等于最大的系数。GAZELLE将大的明文拆成多个较小的块，进行乘法时使用$[u \circ v]=\sum_k\left[2^{w_p k} u \circ v_k\right]$而不是整个大数。允许进行更多的同态计算，而不会过早超过噪声上限。

Perm置换密文中打包的多个数据，不需要解密。SIMD打包以后，多个数据都在一个密文中，矩阵乘法和卷积需要让不同位置的数据参与不同的乘加组合，所以需要重新排列slot。Perm需要对密文的多项式表示进行复杂转换，而不是简单的向量位置交换。Perm也会增加噪声$\eta_u^{\prime} \approx \eta_u+\eta_{\text {rot }}$。

AHE中同态加法实际是2048bit整数模乘，明文乘法实际上也是大整数模幂$\operatorname{Enc}(x)^w$，且Paillier不适合SIMD打包，无法满足不同slot分别乘不同明文以及perm操作。m的选择在perm旋转的简单性和NTT运算复杂度之间折中，选择m=4096，q的选择可以简化模约减的计算$2^{60} \equiv \delta(\bmod q)$，同时可以在不超过机器字范围的情况下多次加法操作，最后再统一reduction减少大量模运算。

## ==GAZELLE协议：==
PAHE线性层——GC非线性层——PAHE线性层——GC非线性层——...
每经过一次非线性层，就在密文和秘密共享之间转换一次。通过服务器生成随机数来对密文输入进行掩盖，得到两方的秘密分享，非线性计算完成后，将分享再转换成密文形式。

=={b}naive==把矩阵 $W$ 的每一行分别与加密向量 $v$ 做 SIMD 逐槽相乘，再通过Rotate-and-Sum求内积，因此计算正确但需要大量昂贵的Rotation，并且最终产生 $n_o$ 个密文，通信效率很差。围绕减少Rotation并让输出尽可能装进少量的ciphertext中进行优化。
=={g}Rotation次数==$n_o \log n_i$，每一个输出都需要做一次Rotate-and-Sum（$\log n_i$），结合行数$n_0$因此Rotation成本为$N_{\text {rotation }}=n_o \log _2 n_i$。
=={g}噪声增长==为$\eta \eta_{\text {mult }} n_i+\eta_{\text {rot }}\left(n_i-1\right)$，主要由乘加和rotation造成，原密文噪声为$\eta$，通过SIMDScmult增长为$\eta \rightarrow \eta \eta_{\text {mult }}$，其中$\eta_{\text {mult }} \approx\|v\|_{\infty \sqrt{n}}^{\prime}$为打包明文多项式最大系数$\times$slot数量。rotation一次的噪声为$\eta_{\text {rot }}$，所以噪声增长为原噪声$\times 2 + \eta_{\text {rot }}$。

=={b}output packing==后处理$y_1$、$y_2$等，需要再进行一次SIMDScMult使除了第一个slot外清零，需要提高$q$的定义，但又会与机器字长冲突，且每次计算出的$y_i$还需要rotation才能求出和。
=={g}Rotation次数==$n_o \log n_i+n_o-1$，在naive计算出每个独立的输出后，通过$n_0 - 1$次rotation将$n_0$个ciphertext压缩成一个具有$n_0$个slot的ciphertext。
=={g}噪声增长==为$\eta_{\text {naive }} \eta_{\text {mult }} n_o+\eta_{\text {rot }}\left(n_o-1\right)$，在naive噪声的基础上再做一次SIMDScMult，Rotation操作$n_0 - 1$次后再合并，噪声$n_0$倍。

=={b}input packing==提高ciphertext内slot的利用率，仍存在块内自rotation，且当输入向量本就与n等长时（$n_i = n$）就无法进行input packing优化空间。
=={g}Rotation次数==$\frac{n_o n_i}{n} \log n_i$次，每一份输入的内部仍需要做inner rotation约$\log n_i$次，充分利用slot有$\frac{n_o n_i}{n}$份输入，原来有$n_0$行的输入，现在利用$n$个slot，有$\frac {n}{n_i}$批次的块，则简化了行数，变为$\frac{n_o n_i}{n}$行。
=={g}噪声增长==$\eta_0 \eta_m n_i+\eta_r\left(n_i-1\right)$，经过一次SIMDScMult后噪声放大，inner rotation要把$n_i$个乘积项加和，则有$\eta_0 \eta_m n_i$，等同于上面的naive里rotate-and-sum，噪声为原噪声$\times 2 + \eta_{\text {rot }}$。

=={b}diagonal method==不再让需要相加的elements出现在同一个ciphertext的不同slot中，将矩阵按照对角线重新组织，输入进行$n_i - 1$次rotation，SIMD相乘$D_i \times v_i$，相加就能直接得到packed ciphertext，避免了rotate-and-sum操作，要求矩阵最好是正方形。
=={g}Rotation次数==$N_{\text {rotation }}=n_i-1$，这里主要指的是对输入的旋转，提取到对角线权重后，将输入总共旋转$n_i-1$次。
=={g}噪声增长==$\left(\eta+\eta_{\text {rot }}\right) \eta_{\text {mult }} n_i$，先rotation后SIMDScMult，最后再将$n_i$行相加得到结果，结果会将rotation的噪声乘法放大。

hoisting针对diagonal部分的rotation操作的公共预处理部分进行提取，只进行一次公共预处理（PermDecomp）+多次不同角度的旋转处理（PermAuto），得到对角线组织的旋转结果。

=={b}hybird approach==让rotation数量更接近较小的$n_0$，diagonal中rotation数量为$n_i - 1$，但在FC层中$n_i$远大于$n_0$，例如$W \in \mathbb{R}^{128 \times 1024}$，diagonal仍需要1023次rotation。hybird通过扩展diagonal的组织方式，不需要将输入旋转太多次，乘法级减少了前面input rotations的同时对数级$\log _2 n$增加了后面的output rotations次数，所以hybird几乎总优于naive和diagonal方法。
=={g}Rotation次数==$\frac{n_o \cdot n_i}{n}-1 + \log \frac{n}{n_o}$，这里rotation来自于input diagonal和SIMDScMult后block中rotation-and-sum，input期间研究整个权重矩阵塞进slot为$n$的ciphertext packing中，需要多少block，则block为$\frac{n_o \cdot n_i}{n}$，rotation数量减1，注意计算出的block要应用在有效区域内（$n_i$的范围内）乘法后block内有$\frac {n}{n_0}$（化简后的结果）个partial sums，再做rotation次数为$\log \frac{n}{n_o}$。
=={g}噪声增长==$\begin{gathered}\left(\eta_0+\eta_{\text {rot }}\right) \cdot \eta_{\text {mult }} \cdot n_i \\ +\eta_{\text {rot }} \cdot\left(\frac{n_i}{n_o}-1\right)\end{gathered}$先rotation再SIMDScMult，最后相当于累加$n_i$次得到结果，则乘$n_i$，得到partial sums后再做output rotation，这里简化为$\frac{n_i}{n_0}$个block，rotate-and-sum与上面同理。


## ==Conv层：==
对于Padded SISO，填充后GAZELLE将整个图片放进ciphertext，逐个像素线性放到slot中，卷积核$f_w \times f_h$，GAZELLE把整张图片Rotation不同的位置，最终得到$f_w \times f_h$个旋转版本，分别进行SIMDScMult，相加得到卷积结果。这里的rotation都来自同一个输入ciphertext，因此可以hoisting处理。
SIMD处理体现在Padded image的16个像素同时对应着卷积核的（左上、上、右上、...）不同位置，通过9次rotation来变换不同位置的对应slot值，16个像素值是通过9次rotation同时得到的。

Packed SISO优化Padded中浪费的slot，直接不补padding，使用16个slots，并准备一个明文mask，告诉每一次rotation哪些slot保留，哪些变成0，每一个rotation配一个punctured plaintext，里面包含了卷积权重和大量的0。

每个输入 channel 单独放一个 ciphertext；先把每个 channel 需要的旋转结果算出来，然后这些旋转结果可以被多个输出 channel 重复使用。总的rotation数量为$c_i\left(f_w f_h-1\right)$，SIMDScMult/SIMDAdd次数为$c_o \cdot c_i \cdot f_h \cdot f_w$

一个ciphertext装多个channel，利用SIMD一次并行做多个SISO卷积。Diagonal Grouping与前面diagonal方面类似，只是这里针对的是不同的channel，将多个channel合理排列，分别SISO卷积后，同样利用对角线原理累加即可得到最终的输出通道。

所以相比MiniONN，GAZELLE进一步针对线性层同态加密和非线性层GC两类运算设计了高效的协同协议，同态加密中使用SIMD打包、slot置换和基于格的同态。
与Paillier AHE的区别在于格密码基于多项式和模运算，密文加法表示为模加法，而不是AHE中复杂的大整数相乘取模，密文乘明文也简化为SIMD明文标量乘法，而不是复杂的模幂计算，且AHE不支持SIMD，不具备slot置换接口。

FC层设计Hybird算法降低旋转开销和噪声增长，卷积层设计Packed SISO、Channel Packing算法，使用plaintext减少了slots浪费，同时还利用了Hoisting共享旋转中的公共计算。最终相比MiniONN隐藏了更多的模型细节，包括卷积核大小、步长和层类型等信息。
虽然MiniONN也运用到了SIMD方法，但是它只是将输入复制打包，减少了加密次数和密文传输量，相当于SIMD batching，GAZELLE进一步将SIMD方法运用到了线性代数的算法设计中，优化了矩阵向量的乘法计算，包括SISO卷积方面也实现了SIMD思想。



