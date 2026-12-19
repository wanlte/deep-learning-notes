---
title: 深度学习笔记 Ch1–Ch2 小白讲解
source: https://datawhalechina.github.io/deep-learning-notes/zh/
repo: https://github.com/datawhalechina/deep-learning-notes
tags: [深度学习, PyTorch, 小白讲解, 笔记, Datawhale]
created: 2026-12-20
---

# 深度学习笔记 Ch1–Ch2 小白讲解

这份文档是按 Datawhale《深度学习笔记》原文的顺序，一节一节用大白话讲一遍：这一节在讲什么、核心概念是什么、术语是什么意思、和前后文什么关系、哪里容易搞错。原文里跳过的前置知识（导数、链式法则、batch、Python 魔术方法等）我会在用到之前补上。

**怎么用**：不要一口气读完。一次读一节，读完把"自测"那几题在脑子里过一遍，答不上来就回去看对应小节。第二章每节都配了同名 notebook（`dnnl-notebooks/zh/ch2-pytorch-introduction/`），边读边跑效果最好。

**内容范围**：第 1 章（1.1–1.6）和第 2 章（2.1–2.8），共 14 节，与上一份《Ch1–Ch2 整理》是同一批内容的两种写法：那份是压缩清单，这份是讲解。

---

# 零基础预备知识

后面会反复用到下面这些，先混个眼熟，用到时再回来看。

## 预备 1：导数是什么

只有一个参数时，损失写成 $L(w)$。导数 $\frac{dL}{dw}$ 回答的是：**$w$ 增大一点点，$L$ 会怎么变**。

- $\frac{dL}{dw}>0$：增大 $w$，$L$ 会变大；
- $\frac{dL}{dw}<0$：增大 $w$，$L$ 会变小；
- 绝对值越大，说明 $L$ 对 $w$ 越敏感。

例子：$L(w)=(w-3)^2$，导数 $\frac{dL}{dw}=2(w-3)$。$w=1$ 时导数是 $-4$，说明此时把 $w$ 调大，损失会下降。

## 预备 2：偏导数与梯度

参数不止一个时，$\theta=(w_1,w_2,\ldots,w_n)$。对每个参数单独求导，叫偏导数 $\frac{\partial L}{\partial w_i}$。把所有偏导数按顺序排成一个向量，就是**梯度**：

$$
\nabla_\theta L=\left(\frac{\partial L}{\partial w_1},\frac{\partial L}{\partial w_2},\ldots,\frac{\partial L}{\partial w_n}\right)
$$

梯度不是新东西，它就是"损失对每个参数的变化率"打包在一起。

## 预备 3：链式法则

复合函数求导：$y$ 依赖 $u$，$u$ 依赖 $x$，那么

$$
\frac{dy}{dx}=\frac{dy}{du}\cdot\frac{du}{dx}
$$

像接力：先算 $y$ 对 $u$ 的变化率，再乘上 $u$ 对 $x$ 的变化率。神经网络里一个参数要经过十几层运算才影响损失，靠的就是把这条链一节一节乘回去。

## 预备 4：非凸、临界点、鞍点、Hessian（1.5 会用）

- **凸函数**像一只碗，只有一个最低点；**非凸函数**有山有谷，可能有很多个局部低点。
- 梯度等于 0 的点叫**临界点**。它可能是谷底（局部极小）、山顶（局部极大），也可能是**鞍点**——像马鞍，沿一个方向看是谷底，换个方向看是山顶。
- **Hessian 矩阵**是二阶导数组成的矩阵，它的特征值告诉你"沿各个方向，函数是向上弯还是向下弯"：全向上弯是极小值，全向下弯是极大值，有正有负就是鞍点。

## 预备 5：batch、epoch、step

- **数据集**：$N$ 个训练样本放在一起。
- **batch（批）**：一次喂给模型的一小批样本，比如 64 个。几乎所有训练都是按 batch 进行的。
- **step / iteration**：用一个 batch 做完一次"前向→算损失→反向→更新"，叫一步。
- **epoch（轮）**：把整个训练集从头到尾过一遍，叫一个 epoch。一个 epoch 通常包含很多步。

## 预备 6：Python 的类、魔术方法、with

```python
class Dog:
    def __init__(self, name):     # 创建对象时调用
        self.name = name
    def __len__(self):            # 让 len(dog) 可用
        return 1
    def __getitem__(self, i):     # 让 dog[i] 可用
        return self.name
    def __iter__(self):           # 让 for x in dog 可用
        yield self.name
    def __call__(self, x):        # 让 dog(x) 可用
        return x
```

以双下划线开头和结尾的方法叫**魔术方法**，它们让自定义对象支持 `len()`、`[]`、`for`、`()` 这些语法。PyTorch 的 `Dataset` 就是靠 `__len__` 和 `__getitem__` 实现的。

`with` 是上下文管理器：进入代码块时做一点设置，离开时自动还原。比如 `with torch.no_grad():` 进入时关闭梯度记录，出块时恢复。

## 预备 7：矩阵乘法的形状

线性层做的事是 $y=xW^\top+b$。假设输入 $x$ 的形状是 (batch, in)，权重 $W$ 是 (out, in)，那么 $W^\top$ 是 (in, out)，乘出来是 (batch, out)，偏置 $b$ 是 (out,)，会广播加到每一行上。看不懂形状时，把每个矩阵的形状写在旁边标一遍。

## 预备 8：pickle（2.7 会用）

`torch.save` / `torch.load` 底层用的是 Python 的 pickle，它能把任意 Python 对象存成文件再还原。问题是它还原时会执行对象里藏着的代码，所以加载来路不明的文件有安全风险。新版 PyTorch 推荐 `torch.load(..., weights_only=True)`，只还原张量和简单对象，更安全。

---

# Chapter 1 深度学习简介

第一章不写代码，只建立概念。它回答四个问题：神经网络是什么（1.1）、怎么衡量好坏（1.2）、梯度怎么算（1.3）、参数怎么改（1.4），最后解释为什么这套方法在高维空间里真的能行（1.5）。

## 1.1 神经网络：一个可学习的函数

**这一节在讲什么**：先把"神经网络"这个吓人的词拆掉——它本质就是一个带参数的函数。

**术语小抄**

| 术语 | 大白话 |
|---|---|
| 模型 | 一个从输入到输出的函数 $f$ |
| 参数 $\theta$ | 函数里可以调的旋钮，训练时被不断调整 |
| 参数化函数 | 形式固定、但行为由参数决定的函数，$f(x;\theta)$ |
| 层 | 一组变换，接收上一层的输出，算完交给下一层 |
| 深度 | 模型分多少阶段处理信息 |
| 特征 | 数据里有用的模式，比如边缘、纹理、形状 |

**按原文顺序讲一遍**

1. **机器学习就是在找函数**。图像分类是"图片 → 类别"，情感分析是"句子 → 正面/负面"，气温预测是"过去 7 天 → 明天"，机器翻译是"英文 → 中文"。表面上千差万别，本质都是 $y=f(x)$。
2. **为什么普通函数不够**。算总价用 $y=kx+b$ 就够了，但图片、语音、文本有四个难点：输入维度极高（一张 224×224 彩图是 150528 维）、关系是非线性的、模式是多层次的（先有边缘，再有形状，最后才是物体）、规律散落在大量数据里没法手写。
3. **神经网络的定义**：一类参数化函数，$\hat{y}=f(x;\theta)$。三个关键词要记牢——函数、参数化、可学习。
4. **"可学习"是什么意思**。不是模型像人一样理解了数据，而是参数在迭代优化：初始化 → 预测 → 算偏差 → 调参数 → 重复。原文的类比是可调水龙头：旋钮就是参数，一开始水流不是太大就是太小，看着水流和期望的差距，一点点拧，直到合适。
5. **为什么叫"网络"**。灵感来自生物神经元：单个神经元很简单，大量连起来就能感知、思考。但人工神经网络只借了"很多简单单元连成网"这个结构概念，并没有模仿大脑的工作机制。"神经元""激活"这些词更多是历史习惯。
6. **深度的真正含义**。不是"层数多"，而是把复杂映射拆成多个简单子任务分层处理：浅层认边缘纹理颜色，中层组合成局部形状（尾巴、耳朵），深层整合成"这是一只狗"。
   $$
   \hat{y}=f_L(f_{L-1}(\cdots f_2(f_1(x))\cdots))
   $$
7. **模型到底学到了什么**。不是一份"看到 A 就输出 B"的规则表，而是一组参数。数据里的统计规律（"猫有尖耳朵、圆眼睛"）被编码进了参数取值里。所以它会犯人类觉得好笑的错——原文提到 B 站那个"如何分辨柴犬和面包"的视频。这也是过拟合的伏笔：模型学的是数据里的通用规律，而不是把训练数据背下来。
8. **为什么能适配这么多任务**。因为这些任务都能抽象成"输入 → 输出"的映射，神经网络提供了一种通用的函数建模方式，不用为每个任务手写规则。但不同任务仍要用不同结构：图像看空间特征用 CNN，文本看上下文用 RNN 或注意力，推荐看用户和物品的交互。

**和前后文的关系**：这是全书起点。1.1 说"训练就是调参数让输出更准"，但"更准"还没定义，于是 1.2 引入损失函数。

**容易混 / 容易错**

- "深度 = 层数多"是表面理解，真正的重点是分层处理信息。
- 以为模型学到了规则、理解了什么是猫。它学到的只是参数。
- 把"神经元堆叠"当成本质。表现形式是堆叠，本质是可学习的参数化函数。

**想一想**：一个"根据面积和楼层预测房价"的模型，它的输入、输出、参数分别是什么？如果换成"判断邮件是不是垃圾邮件"，这三个又分别是什么？

## 1.2 损失函数：模型如何知道自己错了多少

**这一节在讲什么**：给"做得好不好"一个可以计算的分数，训练才有目标。

**术语小抄**

| 术语 | 大白话 |
|---|---|
| $y$ | 真实答案（目标值），数据里给的 |
| $\hat{y}$ | 模型的预测值，算出来的 |
| 损失 loss | 一个数，越大说明预测越差 |
| 均方误差 MSE | 回归任务常用：误差平方后取平均 |
| 交叉熵 | 分类任务常用，第 3 章细讲 |
| 训练目标 $J(\theta)$ | 整个数据集上的平均损失，训练就是让它变小 |

**按原文顺序讲一遍**

1. **先分清 $y$ 和 $\hat{y}$**。房价任务里，真实价格 $y=300$，模型预测 $\hat{y}=280$。"预测不准"只是定性说法，训练需要一个数。
2. **最简单的损失**：$L=(\hat{y}-y)^2$。这个例子是 $(280-300)^2=400$。为什么取平方？因为直接用 $\hat{y}-y=-20$ 的话，正负误差会互相抵消（一个高估 20、一个低估 20，加起来是 0，看起来很准）。
3. **关键视角转换**：表面上损失在比较预测和真实值，但因为预测是参数算出来的，所以损失其实是**参数的函数**。训练目标可以写成
   $$
   \min_\theta L(f(x;\theta),y)
   $$
   数据和答案是固定的，我们能改的只有参数。
4. **不同任务用不同损失**。回归（预测连续数值：房价、气温）常用均方误差：
   $$
   L_{\text{MSE}}=\frac{1}{N}\sum_{i=1}^{N}(\hat{y}_i-y_i)^2
   $$
   分类（预测类别：猫/狗/鸟/车）不用 MSE，而用交叉熵，因为分类希望"正确类别的概率尽量大"。选什么损失，本质是在告诉模型"什么样的预测算好"。
5. **一个样本 vs 整个数据集**。单个样本的损失是 $L_i$，整个训练集的目标是平均：
   $$
   J(\theta)=\frac{1}{N}\sum_{i=1}^{N}L(f(x_i;\theta),y_i)
   $$
   实际训练不会一次把整个数据集塞进去，而是每次取一个 batch：
   $$
   L_{\text{batch}}=\frac{1}{B}\sum_{i=1}^{B}L_i
   $$
6. **训练的核心循环**：$x\to f(x;\theta)\to\hat{y}\to L(\hat{y},y)$，然后调参数让下一次损失更小。也就是 Prediction → Loss → Update。
7. **本节留下的问题**：只知道"损失是 10"没有用。参数 $w$ 该调大还是调小？只有一个参数还能试，有几百万个参数就没法试了。我们需要知道"损失对每个参数有多敏感"，这就是**梯度**。

**和前后文的关系**：1.1 说"训练就是调参数"，1.2 给出"往哪个目标调"；1.2 留下"怎么知道往哪调"，1.3 用梯度回答。

**容易混 / 容易错**

- $y$ 和 $\hat{y}$ 写反。记法：帽子 $\hat{}$ 是模型"猜"的。
- 以为所有任务都用平方误差。分类用交叉熵。
- 把"一个样本的损失"当成训练目标。训练目标是整个数据集（实际是 batch）上的平均。

**想一想**：如果损失函数换成 $L=|\hat{y}-y|$（绝对值），还能用吗？有什么缺点？（提示：想想 $y=\hat{y}$ 那个点附近）

## 1.3 前向传播、反向传播与计算图

**这一节在讲什么**：参数该往哪调——靠梯度；梯度怎么高效算出来——靠计算图和反向传播。

**术语小抄**

| 术语 | 大白话 |
|---|---|
| 梯度 | 损失对所有参数的偏导数打包成的向量 |
| 计算图 | 把复杂计算拆成基本运算后画出的依赖关系图 |
| 前向传播 | 顺着图从输入算到损失，得到数值 |
| 反向传播 | 逆着图从损失算回每个参数，得到梯度 |
| 链式法则 | 复合函数求导，一节一节往回乘 |
| 局部导数 | 单个运算自己的求导规则，比如 $z=x^2$ 的导数是 $2x$ |
| 上游梯度 | 从后面节点传回来的梯度 |
| 自动微分 | 框架按计算图自动套链式法则算梯度 |

**按原文顺序讲一遍**

1. **梯度就是偏导数打包**。$L(w)=(w-3)^2$ 在 $w=1$ 时导数是 $-4$，意思是"此时把 $w$ 调大一点，损失会下降"。多个参数时，对每个参数求偏导，排成向量就是梯度。
2. **计算图：把复杂函数拆开**。例：$\hat{y}=wx+b$，$L=(\hat{y}-y)^2$，直接写成 $L=(wx+b-y)^2$ 也能求导，但真实网络是几十层嵌套，不可能整体硬算。拆成基本运算：
   $$
   a=wx,\quad \hat{y}=a+b,\quad e=\hat{y}-y,\quad L=e^2
   $$
   画出来就是计算图。它最大的作用是让你看清：每个中间结果怎么来的、谁依赖谁、某个参数通过哪些路径影响损失。这里 $w$ 的路径是 $w\to a\to\hat{y}\to e\to L$。
3. **前向传播**（取 $x=2,w=3,b=1,y=5$）：
   $$
   a=6\ \to\ \hat{y}=7\ \to\ e=2\ \to\ L=4
   $$
   有一个容易被忽略的细节：前向要**保留中间量**。比如算 $\frac{\partial L}{\partial e}=2e$ 要用到 $e$ 的值。所以前向不只是"算出预测"，它还在为反向传播准备材料。
4. **反向传播**用链式法则从后往前：
   $$
   \frac{\partial L}{\partial w}=\frac{\partial L}{\partial e}\frac{\partial e}{\partial \hat{y}}\frac{\partial \hat{y}}{\partial a}\frac{\partial a}{\partial w}=2e\cdot1\cdot1\cdot x=8
   $$
   $$
   \frac{\partial L}{\partial b}=\frac{\partial L}{\partial e}\frac{\partial e}{\partial \hat{y}}\frac{\partial \hat{y}}{\partial b}=2e=4
   $$
   一句话记住机制：**上游梯度 × 局部导数 = 传给前一个节点的梯度**。从 $L$ 出发时，上游梯度是 1（$\frac{\partial L}{\partial L}=1$）。
5. **为什么反向传播高效**。$w$ 和 $b$ 都要经过 $\hat{y}$、$e$，所以 $\frac{\partial L}{\partial e}$、$\frac{\partial L}{\partial \hat{y}}$ 算一次就够，分给两条分支用。如果对每个参数都从头展开整条链，会重复算很多次。这就是它适合神经网络的原因：一个标量损失、大量参数，正好是反向模式自动微分最擅长的结构。
6. **多路径要相加**。$L=w^2+3w$ 里，$w$ 通过两条路径影响 $L$，所以 $\frac{dL}{dw}=2w+3$。真实网络里同一个张量经常被送到多个分支，反向传播会把各路径的梯度累加。
7. **反向传播不改参数**。它只算出梯度，真正改参数的是更新规则：
   $$
   \theta_{\text{new}}=\theta-\eta\nabla_\theta L
   $$
   回到例子，$\eta=0.1$：$w=3-0.1\times8=2.2$，$b=1-0.1\times4=0.6$，重新前向得 $\hat{y}=5$，$L=0$。这是特意设计的例子，一步到位；真实训练要迭代成千上万次。
8. **自动微分**。框架只需要知道每个基本操作的局部导数（加法对两个输入的导数都是 1；乘法对 $x$ 的导数是 $y$；平方的导数是 $2x$），然后按计算图反向套链式法则。它既不是有限差分近似，也不是把整个网络展开成符号公式再求导。PyTorch 的 `autograd` 做的就是这件事。

**和前后文的关系**：1.2 问"参数往哪调"，本节回答"用梯度"；本节算出梯度但没改参数，1.4 讲怎么用梯度改参数。

**容易混 / 容易错**

- 以为反向传播会自动把参数改好。它只算梯度。
- 以为求梯度要把整个网络写成一个巨型公式求导。实际是拆成基本运算逐个套规则。
- 忘了多路径的梯度要相加。
- 以为自动微分 = 数值差分。它是按计算图精确套导数规则。

**想一想**：如果把例子里的 $x=2$ 换成 $x=0$，$\frac{\partial L}{\partial w}$ 是多少？这说明 $w$ 在这个点上还能不能通过梯度学到东西？

## 1.4 梯度下降：从梯度到参数更新

**这一节在讲什么**：梯度只告诉你方向，真正让模型"学起来"的是沿着负梯度方向改参数。

**术语小抄**

| 术语 | 大白话 |
|---|---|
| 梯度下降 | 沿负梯度方向更新参数 |
| 学习率 $\eta$ | 每一步走多大 |
| 发散 | 学习率太大，参数越来越离谱，loss 上升 |
| 震荡 | 参数在低点两侧来回跳 |

**按原文顺序讲一遍**

1. **为什么是"负"梯度**。梯度指向函数局部上升最快的方向，我们要下降，所以往反方向走。一维时 $\frac{dL}{d\theta}>0$ 就减小 $\theta$，$<0$ 就增大 $\theta$，一个式子 $\theta\leftarrow\theta-\eta\frac{dL}{d\theta}$ 两种情况都覆盖。
2. **数学直觉**（局部线性近似）。改动很小的时候：
   $$
   L(\theta+\Delta\theta)\approx L(\theta)+\nabla_\theta L^\top\Delta\theta
   $$
   取 $\Delta\theta=-\eta\nabla_\theta L$：
   $$
   L(\theta+\Delta\theta)\approx L(\theta)-\eta\|\nabla_\theta L\|^2\lesssim L(\theta)
   $$
   因为 $\|\nabla L\|^2\ge0$，只要学习率够小，损失就会下降。注意这是**局部**结论：梯度只知道当前附近长什么样，不知道全局最低点在哪。原文的比喻是"站在当前位置，看一眼哪里最陡，往下走一小步，再重新观察"。
3. **学习率决定走多远**。以 $L(\theta)=\theta^2$ 为例，梯度是 $2\theta$，更新变成
   $$
   \theta_{t+1}=(1-2\eta)\theta_t
   $$
   $0<\eta<1$ 时参数逐渐靠近 0；$\eta>1$ 时 $|1-2\eta|>1$，参数绝对值越来越大，loss 上升，也就是发散。太小学得慢，太大局部近似失效、来回震荡甚至发散，所以它是最重要的超参数之一。
4. **Backward 和 Update 是两件事**。参数 $\theta=2$，反传算出梯度 $0.5$，此时参数**仍然是 2**；只有执行更新（$\eta=0.1$）才变成 $2-0.1\times0.5=1.95$。这就是 PyTorch 里两行代码的由来：
   ```python
   loss.backward()   # 算"应该怎么改"
   optimizer.step()  # 真正"把参数改掉"
   ```
5. **从一次更新到整个训练**：$\theta^{(0)}\to\theta^{(1)}\to\theta^{(2)}\to\cdots$，希望 $L(\theta^{(0)})>L(\theta^{(1)})>\cdots$。实际用 mini-batch 和复杂优化器时 loss 会波动，不保证每步都降，但整体目标不变。

**和前后文的关系**：1.3 算梯度，本节用梯度。至此"Forward → Loss → Backward → Update"四步齐了。1.5 退一步问：这么简单的规则，凭什么能训出几亿参数的网络？更复杂的更新规则（SGD、Momentum、Adam）在第 4 章。

**容易混 / 容易错**

- 把 `backward()` 当成"学习"。它只是算梯度。
- 以为学习率越大训得越快。太大直接发散。
- 以为 loss 必须每一步都下降。mini-batch 训练里波动是常态。

**想一想**：$L(\theta)=(\theta-3)^2$，从 $\theta=5$ 出发，$\eta=0.1$，手算前两步的 $\theta$ 和 loss（1.6 的练习题就是一步的版本）。

## 1.5 为什么神经网络能够被训练：高维空间中的优化直觉

**这一节在讲什么**：不教新步骤，回答一个更深的疑问——几百万、几十亿参数的非凸问题，为什么只靠局部梯度就能训出来。

**术语小抄**

| 术语 | 大白话 |
|---|---|
| loss landscape | 损失函数在参数空间里的"地形" |
| 临界点 | 梯度为 0 的点，可能是极小、极大或鞍点 |
| 鞍点 | 某些方向像谷底、另一些方向还能下降的点 |
| Hessian | 二阶导数矩阵，描述各方向的弯曲方向 |
| 过参数化 | 参数量远大于完成任务实际需要 |
| 参数对称性 | 不同的参数配置算出完全相同的函数 |
| SGD | 随机梯度下降，每次只用一个 batch 估梯度 |
| 流形假设 | 真实数据虽然高维，但集中在低维结构附近 |
| 泛化 | 在没见过的新数据上也表现好 |

**按原文顺序讲一遍**

1. **别把二维山谷图当真**。$d$ 个参数对应 $L:\mathbb{R}^d\to\mathbb{R}$，十亿参数就是十亿维空间，我们平时画的二维 loss landscape 只是切片或投影。高维里梯度为 0 只说明是临界点，要看 Hessian 的特征值才能分清是极小、极大还是鞍点。高维下只要还有一个方向曲率为负，就存在能离开的方向。所以"优化器几步就掉进小坑出不来"并不是唯一可能的图景。但作者也提醒：**不能**因此推出"高维就没有局部极小值"，这个结论太强。
2. **过参数化：可能根本不需要找唯一答案**。两个参数要满足三个独立条件，可能无解；但参数很多、约束相对少时，满足条件的配置往往是一整片区域（最简单的例子 $\theta_1+\theta_2=1$ 有无穷多解）。再加上**参数对称性**——交换两个等价神经元及下一层对应连接，函数完全不变——所以"唯一最优参数"这个概念本身就不重要。训练更像是"进入某个足够好的低损失区域"。代价是算力、显存和数据需求都更高。
3. **SGD 的随机性帮了忙**。实际训练几乎都用 mini-batch：
   $$
   g_B=\nabla_\theta\frac{1}{|B|}\sum_{i\in B}L_i(\theta)\neq\nabla_\theta L(\theta)
   $$
   它是完整梯度的带噪估计，轨迹更像"总体向下 + 持续抖动"。在平坦区域或鞍点附近，这种扰动有时帮参数离开原地。但不保证逃离所有鞍点，更不保证找到全局最优。这也解释了为什么同样的模型、同样的数据，只要初始化或 batch 顺序不同，最终参数就不同，函数却可能同样好。
4. **数据高维，但可能没那么复杂**。一张 224×224 RGB 图有 150528 个数，但真实自然图像只占像素空间的极小部分（相邻像素相关、轮廓连续、光照连续）。**流形假设**认为：有效数据集中在维度低得多的结构附近。注意它说的是**输入空间**的结构，和第 2 点说的**参数空间**的解结构是两件事，而且它也不是已被严格证明的定理。
5. **优化 ≠ 泛化**。以上只解释了"为什么训练 loss 能降下来"。更神奇的是：参数量远大于样本数的网络完全有能力背下训练集，为什么它在没见过数据上也准？这涉及数据分布、网络结构的归纳偏置、优化器的隐式偏置、正则化、数据增强、模型规模，至今没有统一答案。

**和前后文的关系**：第一章的收尾，把 1.1–1.4 的机制放到更大的图景里。第二章开始把这些概念落到 PyTorch 上。

**容易混 / 容易错**

- 把二维地形图的直觉直接搬到高维。
- 把"过参数化让训练更容易"理解成"参数越多永远越好"。
- 把输入空间的数据流形和参数空间的解结构混成一件事。
- 把这一节当成严格定理。它讲的是直觉，作者反复强调结论不能说得太绝对。

**想一想**：作者为什么说"固定随机种子只是尽量可复现，而不是保证完全相同"？（提示：这一节提到的随机性来源，加上硬件和底层库差异）

## 1.6 练习题

先自己答，再展开看答案。

1. 神经网络可以看成 $\hat{y}=f(x;\theta)$，其中 $\theta$ 表示模型的 ______。训练过程本质上是不断调整 $\theta$，使训练数据上的损失函数尽可能 ______。
2. 关于反向传播和参数更新，正确的是：A 反向传播会在算梯度的同时自动修改参数；B 反向传播负责算梯度，参数更新负责根据梯度真正改参数；C 只要完成前向传播，参数就会自动更新；D 梯度下降负责算梯度，反向传播负责选学习率。
3. 高维损失地形中某点梯度为 0，正确的是：A 一定是全局最小；B 一定是局部最小；C 可能是局部最小、局部最大或鞍点，要看局部曲率；D 说明梯度下降失效。
4. 代码题：$\theta=5$，$lr=0.1$，$L=(\theta-3)^2$，做一次更新后打印 theta、loss1、loss2，并解释为什么 theta 会靠近 3。

<details>
<summary>参考答案与讲解</summary>

1. **参数；减小**。$\theta$ 决定模型当前实现的函数，训练目标就是让损失尽可能小。
2. **B**。反向传播只算梯度（1.3），改参数是更新规则的事（1.4）。
3. **C**。梯度为 0 只说明是临界点，高维里要看 Hessian 才能分清（1.5）。
4. 输出 **4.6；4.0；2.56**。初始梯度 $2(\theta-3)=4>0$，说明增大 $\theta$ 会让 loss 变大，于是 $\theta\leftarrow5-0.1\times4=4.6$，loss 从 4.0 降到 2.56。这一步走完离最低点 $\theta=3$ 还有距离，说明学习率 0.1 时需要多步才能收敛。

</details>

---

# Chapter 2 PyTorch 入门

第二章把第一章的概念落到代码上。顺序是：梯度怎么算（2.1）→ 哪些计算不用记（2.2）→ 数据怎么进来（2.3）→ 模型怎么组织（2.4）→ 参数怎么更新（2.5）→ 怎么串成完整训练（2.6）→ 中断后怎么续（2.7）。每一节都配了同名 notebook，建议边读边跑。

## 2.1 自动微分：从前向计算到反向传播

**这一节在讲什么**：1.3 讲的反向传播，在 PyTorch 里到底是怎么自动完成的。

**术语小抄**

| 术语 | 大白话 |
|---|---|
| autograd | PyTorch 的自动微分引擎 |
| `requires_grad=True` | 声明这个张量要被"追责"，需要算梯度 |
| `grad_fn` | 记录"我是由什么运算算出来的" |
| 叶子张量 | 直接创建、不是算出来的张量，通常是参数 |
| `backward()` | 从某个输出出发反向回溯，把梯度写回叶子 |
| 上游梯度 `gradient=` | 非标量输出时，要告诉框架从输出端传回什么 |
| `create_graph=True` | 把"求导这个过程"也记进计算图，用于高阶导数 |
| `retain_graph=True` | 反传后不释放计算图，允许再用一次 |
| VJP / JVP | Jacobian 与向量的乘积，反向 / 正向模式 |
| 原地操作 | `add_()`、`relu_()` 这类直接改张量本身的操作 |

**按原文顺序讲一遍**

1. **核心机制一句话**：前向传播时顺手记账，反向传播时沿着账本回溯。不是符号求导。
2. **例子** $z=\sin(x\cdot y)$：
   ```python
   x = torch.arange(1.0, 5.0, requires_grad=True)
   y = torch.arange(5.0, 9.0, requires_grad=True)
   q = x.dot(y)      # q = x·y
   z = q.sin()       # z = sin(q)
   z.backward()
   ```
   前向做完，`z.grad_fn` 是 `SinBackward0`，`q.grad_fn` 是 `DotBackward0`，`x`、`y` 的 `grad_fn` 是 `None`（它们是叶子）。**可求导不等于已经有梯度**：调 `backward()` 之前 `x.grad` 是 `None`，不是 0。
3. **`backward()` 做了什么**。从 `z` 出发找它的 `grad_fn`，按 `sin` 的求导规则把梯度传给 `q`，再按 `dot` 的规则传给 `x` 和 `y`。每个需要梯度的叶子前面都有一个 `AccumulateGrad` 节点，负责把梯度累加进 `.grad`。可以用 `grad_fn.next_functions` 把这条链打印出来看。手算验证：$\frac{\partial z}{\partial x}=\cos(q)\cdot y$，$\frac{\partial z}{\partial y}=\cos(q)\cdot x$，和 PyTorch 结果一致。
4. **非标量为什么不能直接 backward**。标量默认从 1 开始反传，没有歧义；矩阵 `Z` 就得说清楚"对哪个方向求"。所以要么显式给上游梯度，要么先规约成标量：
   ```python
   Z.backward(gradient=torch.ones_like(Z))   # 等价于 Z.sum().backward()
   ```
   这也是为什么损失函数都设计成标量——训练循环里就能直接 `loss.backward()`。
5. **高阶导数**。`backward()` 是为训练设计的（梯度累加进 `.grad`、默认释放图）。要让"梯度还能再求导"，用 `torch.autograd.grad(z, (x, y), create_graph=True)`；要在同一张图上多次反传，加 `retain_graph=True`。更常见的做法是重新前向一次拿一张新图。
6. **VJP 与 JVP**。一般函数的导数是 Jacobian $J=\frac{\partial f}{\partial x}\in\mathbb{R}^{m\times n}$，但 $m,n$ 很大时显式构造太贵，所以实际算的是 Jacobian 与向量的乘积：

   | 模式 | 算的是 | 适合 |
   |---|---|---|
   | 反向模式（VJP） | $v^\top J$ | 输出维度小、输入维度大，如神经网络训练（标量 loss + 大量参数） |
   | 正向模式（JVP） | $Ju$ | 输入维度小、输出维度大，如科学计算、敏感性分析 |

7. **四个常见坑**（原文 2.1.6）：
   - 默认反传一次后释放计算图，连续两次 `backward()` 报错 → `retain_graph=True`。
   - `.grad` 默认**累加**不覆盖 → 训练循环要 `zero_grad()`。
   - 只有叶子存梯度，中间节点 `.grad` 是 `None`（会带 UserWarning）→ 调试用 `retain_grad()`。
   - 原地操作可能破坏反传需要的中间信息，对需要梯度的叶子做原地修改会直接报错。

**和前后文的关系**：把 1.3 的"计算图 + 链式法则"对应到 autograd。2.2 接着问：不是所有计算都需要记账，怎么关掉。

**容易混 / 容易错**

- 以为 `requires_grad=True` 的张量一开始就有梯度。梯度是反传的产物。
- 非标量直接 `backward()` 报 RuntimeError，还以为代码写错了。
- 不知道梯度会累加，于是 loss 越训越怪。
- 以为自动微分是"用数值差分近似"。

**想一想**：为什么训练时把损失设计成标量这么重要？如果 loss 是形状 (batch, 1) 的张量，`loss.backward()` 会怎样？

## 2.2 梯度模式：控制计算图的记录

**这一节在讲什么**：验证和推理时不需要梯度，怎么让框架别白记账。

**术语小抄**

| 术语 | 大白话 |
|---|---|
| 梯度模式 | 当前这段代码要不要记录计算图 |
| `torch.no_grad()` | 这段计算先别记 |
| `torch.enable_grad()` | 在 no_grad 里局部重新打开记录 |
| `torch.set_grad_enabled(bool)` | 用一个布尔值统一控制 |
| `torch.inference_mode()` | 这段就是纯推理，结果永远不进自动微分 |
| 推理张量 | inference_mode 里创建的张量，不能再改回可导张量 |

**按原文顺序讲一遍**

1. **默认尽量记账**。`nn.Linear` 的参数默认 `requires_grad=True`，所以 `model(x)` 的输出会被追踪。这是训练时想要的行为。
2. **一句话区分**：`requires_grad` 是**张量的属性**（它有没有资格被追踪）；`no_grad()` 等是**上下文状态**（这段代码现在记不记录）。
3. **`no_grad()`**：块内计算照常执行，但结果没有 `grad_fn`，后续基于它的计算也不再被追踪，`loss.backward()` 会报错。它**不改**张量自己的 `requires_grad`；出块后恢复；块里创建的张量之后仍然可以 `requires_grad_()`。所以验证循环常写成：
   ```python
   model.eval()
   with torch.no_grad():
       for X, y in valid_loader:
           y_pred = model(X)
   ```
4. **`enable_grad()` 与嵌套**。模式可以嵌套，像栈一样进出恢复。典型场景：外层整体在 `no_grad()` 里，中间有一小段想看梯度。`torch.set_grad_enabled(training)` 用一个布尔值同时服务训练和验证分支。
5. **`inference_mode()`** 更激进：产生的推理张量从一开始就不参与 Autograd，之后再 `requires_grad_()` 会报 RuntimeError。更快更省内存，但语义是"永远不参与反传"。官方验证示例通常仍用 `no_grad()`，部署和批量生成才用 `inference_mode()`。

**三种模式怎么选**

| 场景 | 用什么 |
|---|---|
| 训练 | 默认模式 |
| 验证、评估、特征提取 | `torch.no_grad()` |
| 部署、批量生成、确定不反传 | `torch.inference_mode()` |

**和前后文的关系**：2.1 讲梯度怎么算出来，本节讲哪些计算要记。2.3 把视角往前挪到数据。

**容易混 / 容易错**

- 以为 `no_grad()` 会把张量的 `requires_grad` 改成 False。它不会。
- 以为 `inference_mode()` 出来的张量之后还能参与训练。不能。
- 验证时只写 `model.eval()` 不写 `no_grad()`，白占显存（这一点 2.4 还会再强调）。

**想一想**：为什么"只是暂时不想记梯度"用 `no_grad()` 而不是 `inference_mode()`？如果以后想在同一段代码里加个梯度调试，会出什么问题？

## 2.3 数据加载：Dataset、DataLoader 与批处理

**这一节在讲什么**：数据怎么按 batch 喂给模型，以及打乱、变长、多进程这些杂事谁来管。

**术语小抄**

| 术语 | 大白话 |
|---|---|
| `Dataset` | 定义"一个样本长什么样、怎么取出来" |
| map-style Dataset | 能用下标随机访问的数据集，实现 `__len__` + `__getitem__` |
| `IterableDataset` | 只能顺着数据流往下迭代的数据集，实现 `__iter__` |
| `DataLoader` | 把很多样本组织成 mini-batch |
| `collate_fn` | 一个 batch 里的样本怎么拼 |
| `num_workers` | 用几个子进程提前加载数据 |
| `persistent_workers` | 子进程是否跨 epoch 保留 |
| `pin_memory` | 把 batch 放进锁页内存，加速 CPU→GPU 拷贝 |
| `non_blocking=True` | 拷贝尽量异步，和计算重叠 |
| spawn / fork | 两种启动子进程的方式，Windows 用 spawn |

**按原文顺序讲一遍**

1. **为什么不能自己切片**。手写 `X[:batch_size]` 能跑，但打乱、最后一个不满的 batch、图片文件、变长样本、GPU 等 CPU 这些问题全要自己管。这些是**数据管道**的问题，不是模型的问题。
2. **Dataset**：统一接口 `dataset[index]`。map-style 只需回答两个问题——有多少样本（`__len__`）、给下标怎么取（`__getitem__`）。纯张量用内置 `TensorDataset` 就行；图片、文本就在 `__getitem__` 里读文件、做预处理、返回标签。
3. **DataLoader**：取样本、拼 batch、按 `shuffle=True` 每 epoch 打乱。两者的关系是：
   ```text
   Dataset:    index -> sample
   DataLoader: samples -> batch
   ```
4. **`collate_fn` 是打包规则**。默认规则会把形状一致的张量自动 stack（32 个 `(10,)` 变成 `(32, 10)`）。样本长度不一致时（NLP 变长句子）默认拼接会失败，就要自己写：padding 到当前 batch 的最大长度，并返回 lengths。目标检测（每张图框数不同）、多模态（图像+文本+mask+元数据）同理。
5. **`num_workers`**：让子进程提前准备 batch，主进程训练时直接取，数据加载和计算就能重叠。但有三个副作用：内存开销（每个 worker 持有 dataset 副本）、调试困难（报错只显示 "DataLoader worker exited unexpectedly"，先改回 0）、跨平台差异（Linux 用 fork 启动快；Windows 用 spawn，子进程重新导入脚本，所以入口必须放进 `if __name__ == '__main__':`，且 dataset、`collate_fn` 要可序列化）。**在 Jupyter Notebook 里调试时不要用 `num_workers>0`**。
6. **`persistent_workers=True`**：epoch 结束后不关 worker，省掉重复启动开销。只在 `num_workers>0` 时有意义；代价是内存一直占着，dataset 内部状态会跨 epoch 保留。
7. **`pin_memory`**：把 batch 放在不会被换页的内存里，GPU 拷贝更快，配合 `.to(device, non_blocking=True)`。它**不是**能不能训练的开关，只是传输效率开关。CUDA 训练值得试，CPU 训练没必要。
8. **`IterableDataset`**：流式数据、超大文件顺序扫描、在线生成样本这类不能随机访问的数据用。`shuffle=True` 对它不生效（要自己实现 buffer shuffle）；配多 worker 时要用 `get_worker_info()` 手动分片，否则各 worker 会读到重复样本。
9. **设备获取**推荐用 `torch.accelerator`（PyTorch 2.6 引入），比 `torch.device('cuda' if ... else 'cpu')` 更能适配 CUDA / XPU / MPS：
   ```python
   device = torch.accelerator.current_accelerator(check_available=True)
   if device is None:
       device = torch.device('cpu')
   ```

**参数怎么定**（原文 2.3.8）：没跑通先 `num_workers=0`；GPU 等数据再加 worker；CUDA 拷贝明显试 `pin_memory=True`；epoch 多且 worker 启动慢试 `persistent_workers=True`；样本拼不起来写 `collate_fn`。

**和前后文的关系**：前两节讲模型内部的计算，本节讲数据怎么进来。2.4 讲模型本身怎么组织。

**容易混 / 容易错**

- 在 notebook 里开 `num_workers>0`，遇到奇怪报错找不到原因。
- Windows 上写了 `num_workers>0` 却没把入口放进 `if __name__ == '__main__':`，导致递归创建进程或卡死。
- 以为 `pin_memory` 影响正确性。它只影响速度。
- IterableDataset 配多 worker 忘了分片，数据重复。

**想一想**：一个文本分类数据集，每条句子长度不同，如果你直接用默认 DataLoader，会在哪一步报错？该怎么改？

## 2.4 nn.Module：组织模型、参数与状态

**这一节在讲什么**：模型怎么写才像个"模型"——参数、缓冲区、子模块、状态保存、训练/评估模式都由 `nn.Module` 统一管。

**术语小抄**

| 术语 | 大白话 |
|---|---|
| `nn.Module` | PyTorch 组织计算、参数、缓冲区、子模块的容器 |
| `forward()` | 描述输入怎么变成输出 |
| `nn.functional` | 不保存状态的函数版本，参数要显式传 |
| `nn.Parameter` | 赋值给 Module 属性时会被自动注册成模型参数的张量 |
| buffer | 属于模型状态、要保存和移动设备，但不该被优化器更新的张量 |
| `state_dict()` | 名字 → 张量的字典，模型的全部状态 |
| `train()` / `eval()` | 切换模块行为（Dropout、BatchNorm） |
| Lazy Module | 第一次 forward 时才确定并初始化参数的模块 |
| `ModuleList` / `ModuleDict` / `Sequential` | 能被自动注册的子模块容器 |

**按原文顺序讲一遍**

1. **为什么需要 Module**。手写 `weight`、`bias` 两个张量能算，但参数多了就得手动收集，还有搬 GPU、存状态、切模式等一堆工程问题。Module 把这些统一管起来。
2. **自动注册**。把 `nn.Parameter` 赋值给 Module 属性，它就自动成为模型参数，`parameters()` 会递归找出所有参数。普通张量即使 `requires_grad=True` 也不会被注册（原文的 `BadLinear`），优化器就拿不到它。也可以 `register_parameter('bias', None)` 显式声明"有这个位置但当前没有参数"。
3. **调用方式**：写 `linear(x)` 而不是 `linear.forward(x)`。`__call__` 内部除了调 `forward()` 还会处理 hooks 等逻辑。
4. **nn.Module vs nn.functional**。前者带状态（持有参数、会被注册），后者是不保存状态的函数。`nn.Linear` 的 forward 内部本质就是 `F.linear(x, self.weight, self.bias)`。没参数的操作用 `F.relu` 更轻；有训练/评估行为差异的（Dropout）写成 `nn.Dropout` 才能跟随 `train()/eval()` 切换。
5. **Buffer**。BatchNorm 的 running mean/var、预计算的位置编码表这类张量：属于模型状态、要保存加载、要跟着 `model.to(device)` 移动，但不该被优化器更新。用 `register_buffer()` 注册。`persistent=False` 的 buffer 仍会移动设备但**不进** `state_dict`，适合可重新生成的缓存（如 causal mask）。

   | 类型 | 模型状态 | 被优化器更新 | 进 state_dict | 跟 `model.to(device)` |
   |---|---|---|---|---|
   | Parameter | 是 | 通常是 | 是 | 是 |
   | Buffer | 是 | 否 | 默认是 | 是 |

6. **子模块嵌套**。Module 赋值给 Module 属性会自动注册，参数名里的点号表示层级（`fc1.weight`）。遍历方法：

   | 方法 | 返回 |
   |---|---|
   | `children()` / `named_children()` | 直接子模块 |
   | `modules()` / `named_modules()` | 自己和所有后代（第一个名字是空串） |
   | `parameters()` / `named_parameters()` | 所有参数（递归） |
   | `buffers()` / `named_buffers()` | 所有 buffer |

   **放进普通 Python list/dict 不会被注册**，要用 `nn.ModuleList` / `nn.ModuleDict`；严格顺序执行用 `nn.Sequential`。
7. **state_dict**。保存：`torch.save(model.state_dict(), 'model.pt')`；加载：先建同结构模型，再 `model.load_state_dict(torch.load('model.pt'))`。核心思想：**模型结构由 Python 代码定义，模型状态由 state_dict 保存**。结构不匹配会报错或返回 `IncompatibleKeys`（missing / unexpected keys）。
8. **`train()` / `eval()` 控制模块行为，不是控制是否记录计算图**。Dropout 训练时随机丢弃、评估时直通；BatchNorm 训练时用当前 batch 统计量并更新 running stats、评估时用保存的统计量。`eval()` 等价于 `train(False)`，递归作用于所有子模块。所以验证时两句都要写：
   ```python
   model.eval()
   with torch.no_grad():
       y_pred = model(x)
   ```
   原文提醒：即使网络里没有 Dropout/BN，也要养成训练 `train()`、评估 `eval()` 的习惯。
9. **Lazy Module**（`nn.LazyLinear`、`nn.LazyConv2d`）：先不创建完整参数，第一次 forward 看到真实输入再按形状初始化（此时参数是 `UninitializedParameter`，访问 `.size()` 会报错）。好处是不用手算卷积后的展平维度：28×28 输入经两次 `MaxPool2d(2)` 后 $16\times7\times7=784$ 自动得到。注意三点：初始化前不能依赖参数形状写逻辑；保存前先跑一次真实 batch；之后输入的相关维度必须和第一次一致。

**和前后文的关系**：2.1–2.3 讲了梯度、数据，2.4 把模型本身组织起来。2.5 讲参数怎么被更新。

**容易混 / 容易错**

- 用 `torch.randn(..., requires_grad=True)` 当模型参数，优化器根本拿不到。
- 直接调 `model.forward(x)`。
- 用 list/dict 装子模块，`parameters()` 找不到它们，训练时这些层永远不更新。
- 以为 `model.eval()` 会关掉自动微分。它不会。
- Lazy 模型没跑过 forward 就保存，`state_dict` 里是未初始化参数。
- 以为 `state_dict` 存了网络结构。它只存张量，结构在代码里。

**想一想**：为什么 Dropout 没有可学习参数，作者仍建议写成 `nn.Dropout` 而不是用 `F.dropout`？

## 2.5 优化器：从手动更新到参数组与状态管理

**这一节在讲什么**：`optimizer` 到底在管什么——清梯度、按规则改参数、分组设置、内部状态。

**术语小抄**

| 术语 | 大白话 |
|---|---|
| `optimizer.step()` | 按梯度和内部状态真正改参数 |
| `zero_grad()` | 清掉旧梯度 |
| `set_to_none` | 清梯度时置 `None`（默认）还是置 0 |
| 参数组 param_groups | 给不同参数配不同的学习率等超参数 |
| weight decay | 权重衰减，一种正则化 |
| 动量 momentum | 优化器记住的历史梯度信息 |
| `exp_avg` / `exp_avg_sq` | Adam 维护的一阶矩、二阶矩 |
| `optimizer.state_dict()` | 优化器自己的状态和配置 |
| `foreach` / `fused` | 优化器的两种加速执行方式 |
| `differentiable=True` | 让 step 过程本身也能求导（很少用） |
| 梯度累积 | 故意不清梯度，多个 batch 累加后再更新一次 |

**按原文顺序讲一遍**

1. **手动更新可行但麻烦**。`with torch.no_grad(): param -= lr * param.grad` 能跑，但清梯度、不同学习率、动量存哪、怎么存进度、大模型逐个更新慢，这些都要自己管——`torch.optim` 就是解决这些的。
2. **最小三行**：
   ```python
   optimizer.zero_grad()   # 清旧梯度
   loss.backward()         # 算梯度，写进 .grad
   optimizer.step()        # 真正改参数
   ```
   注意 `backward()` 只把梯度写进 `.grad`，改参数的是 `step()`。
3. **为什么必须 `zero_grad`**。`.grad` 默认累加：同一个 `w` 连续两次 `backward()`，梯度从 2 变成 4（2+2）。不清零，当前 batch 的梯度就混着前面的。**梯度累积**则是故意利用这个特性：4 个 mini-batch 各 `loss/4` 后 backward，最后只 `step()` 一次，等效大 batch。
4. **`set_to_none`**。默认 `True` 把 `.grad` 置 `None`（"还没有梯度"，更省内存）；`False` 置 0（"有梯度，值为 0"）。如果代码假设 `.grad` 一定是张量，要留意这个区别。
5. **参数组**。传字典列表，每组有自己的 lr、weight decay，没写的用构造函数默认值。典型用法：微调时 backbone 用小学习率、head 用大学习率；bias 和 norm 层参数不做 weight decay（原文的 `split_weight_decay_params`）。
6. **优化器也有状态**。`optimizer.state_dict()` 里有 `state`（每个参数的内部状态）和 `param_groups`（配置）。AdamW 会出现 `step`、`exp_avg`、`exp_avg_sq`；带 momentum 的 SGD 有动量缓冲区。所以续训只存 `model.state_dict()` 不够。
7. **foreach / fused** 不改数学含义，只改执行方式：

   | 方式 | 特点 |
   |---|---|
   | for-loop | 逐张量更新，兼容性最好 |
   | foreach | 打包成批操作，GPU 上通常更快，峰值显存可能更高 |
   | fused | 多个操作融进更少 kernel，可能最快，支持范围更有限 |

   默认让 PyTorch 自己选，性能调优时再手动指定。
8. **`step()` 默认在 no_grad 下执行**，因为普通训练不关心"更新过程本身怎么求导"。元学习、可微优化才设 `differentiable=True`，代价是更多内存。

**和前后文的关系**：1.4 的梯度下降在代码里就是 `optimizer.step()`。2.6 把数据、模型、优化器串成完整训练循环。

**容易混 / 容易错**

- 忘了 `zero_grad()`，loss 曲线莫名其妙。
- 以为 `step()` 会自动清梯度。它不会。
- 续训时只保存模型参数，Adam 的历史状态丢了，训练轨迹和原来不一样。
- 以为 `foreach` / `fused` 改变了优化算法。它们只是执行方式。

**想一想**：微调预训练模型时，为什么 backbone 用小学习率、随机初始化的 head 用大学习率？

## 2.6 训练循环：把数据、模型和优化器连接起来

**这一节在讲什么**：给一套后面反复用的训练模板，而不是从零讲训练。

**术语小抄**

| 术语 | 大白话 |
|---|---|
| 随机种子 seed | 固定随机性，让实验尽量可复现 |
| `torch.accelerator` | 统一获取当前可用加速器的接口 |
| TorchMetrics | 把 accuracy、F1 这类指标做成有状态对象 |
| `update()` / `compute()` / `reset()` | 累积一个 batch / 算出结果 / 清空状态 |
| `random_split` | 把一个数据集随机切成训练集和验证集 |
| `Generator` | 独立的随机数发生器，不受其他随机操作影响 |
| `train_one_epoch` / `evaluate` | 训练一轮 / 验证一轮 |

**按原文顺序讲一遍**

1. **为什么需要模板**。三行核心（`zero_grad / backward / step`）之外还有一堆每次都要处理的边界：随机性、设备选择、整个 epoch 的 loss 统计、验证时关梯度、指标跨 batch 累积。模板化之后，换模型、换数据、换指标，框架不动。
2. **固定随机种子**。随机性来源：参数初始化、数据集划分、DataLoader 打乱、Dropout、底层非确定性算子。`set_seed` 同时设 Python、NumPy、PyTorch，并可用 `torch.use_deterministic_algorithms` 尽量确定性。但固定种子只是"尽量可复现"，不同硬件、不同版本仍可能有细微差异。
3. **选设备**。`torch.accelerator.current_accelerator(check_available=True)`，没有就退回 CPU。记住：**模型在哪里，数据就要在哪里**。
4. **数据**。MNIST + `random_split` 切 50000/10000。细节：给 `random_split` 单独传一个 `Generator`，这样划分不受前面模型初始化、随机张量等操作影响。
5. **指标用 TorchMetrics**。手写 accuracy 只适合最简单情况，跨 batch 累积、分布式同步都麻烦。接口是 `update()` 累积、`compute()` 出结果、`reset()` 清状态。metric 有状态，所以每个 epoch 开头要 `reset()`，训练和验证最好各用一份。
6. **`train_one_epoch`**：`model.train()` → `metric.reset()` → 每个 batch 搬数据、前向、算 loss、三行更新、`total_loss += loss.item()`、`metric.update(logits.detach(), y)` → 返回平均 loss 和指标。
7. **`evaluate`** 三个区别：`model.eval()`、不 backward 不 step、用 `torch.inference_mode()`。
8. **`train_and_evaluate`** 把多轮串起来，打印每轮 loss、指标、验证 loss、验证指标。
9. **一个被作者明说的不严谨处**：loss 按 batch 简单平均，最后一个不满的 batch 会带来误差；更严谨是按样本数加权，或 DataLoader 设 `drop_last=True`。模板为了简洁先这样。
10. **模板没覆盖的**：混合精度、梯度裁剪、学习率调度器、checkpoint、多 GPU/多进程、profiling、`torch.compile`。

**和前后文的关系**：把 2.1–2.5 的组件连成一条完整链路。2.7 补上"训练中断了怎么办"。

**容易混 / 容易错**

- 验证时忘了 `model.eval()` 或忘了 `no_grad()`。
- metric 不 `reset()`，上一个 epoch 的统计混进来。
- 模型在 GPU、数据在 CPU，直接报错。
- `random_split` 不传独立 `Generator`，数据划分跟着前面随机操作变。

**想一想**：如果把 `train_one_epoch` 里的 `optimizer.zero_grad()` 删掉，loss 和指标会怎么变？为什么？

## 2.7 Checkpoint：中断训练后如何继续

**这一节在讲什么**：训练到一半断了（kernel 重启、服务器断开、任务被终止），怎么把"训练现场"存下来再接着跑。

**术语小抄**

| 术语 | 大白话 |
|---|---|
| checkpoint | 保存下来的训练现场 |
| `model.state_dict()` | 模型参数 + persistent buffer |
| `optimizer.state_dict()` | 优化器内部状态 + 参数组配置 |
| `map_location` | 把 checkpoint 里的张量加载到指定设备 |
| `weights_only=True` | 只还原张量和简单对象，更安全 |

**按原文顺序讲一遍**

1. **只推理**：`torch.save(model.state_dict(), 'model.pt')`，之后重建同结构模型再 `load_state_dict`。够了。
2. **要续训就不够**。优化器状态（Adam 的一阶/二阶矩、带 momentum 的 SGD 的动量缓冲区）不在 `model.state_dict()` 里。最小 checkpoint：
   ```python
   checkpoint = {
       'epoch': epoch,
       'model': model.state_dict(),
       'optimizer': optimizer.state_dict(),
       'history': history,      # 可选
   }
   torch.save(checkpoint, path)
   ```
3. **加载流程**：先**重新创建**同样结构的模型和优化器（此时是随机初始化的），再分别 `load_state_dict`，然后**从 `epoch + 1` 开始**继续。两个细节：`map_location=device` 解决保存和加载设备不一致（比如 GPU 存的、CPU 上加载）；`weights_only=True` 减少 pickle 反序列化的安全风险（只含张量和简单对象时可用，存了自定义类对象则不能），这也是推荐存 `state_dict` 而不是整个模型对象的原因。
4. **只加载模型不加载优化器会怎样**。不是错，模型权重确实恢复了，但优化器内部状态丢失，恢复后的训练轨迹不再等价于"从原地继续"。加载预训练模型开始新任务时只加载模型就够了。
5. **还可以存什么**：lr scheduler 状态、GradScaler（混合精度缩放因子）、global step、当前最好验证指标、实验配置、RNG 状态、DataLoader 状态（只有想在 epoch 中途恢复才重要）。本节用"每个 epoch 结束存一次"的简单策略，所以从下一个 epoch 开始。

**和前后文的关系**：2.6 的模板没处理中断，本节补上。第二章到这里形成完整链条：autograd 算梯度 → Module 组织模型 → loss 定义目标 → optimizer 更新参数 → 训练模板串起来 → checkpoint 保存现场。

**容易混 / 容易错**

- 续训只存模型参数。
- 加载后从 `epoch` 而不是 `epoch + 1` 继续，重复训练一轮。
- 加载前没重建同结构模型，或结构对不上。
- `torch.load` 不设 `map_location`，换设备时报错。

**想一想**：为什么原文说"保存的是状态，而不是整个运行环境"？如果直接 `torch.save(model, path)` 保存整个模型对象，会有什么麻烦？

## 2.8 练习题

先自己答，再展开看答案。

1. 最常见的 map-style `Dataset` 通常要实现 ______ 和 ______ 两个方法；`DataLoader` 的主要作用是把多个样本组织成可以用于训练的 ______。
2. 关于 `model.eval()` 和 `torch.no_grad()`，正确的是：A eval 会自动关闭 Autograd；B no_grad 会把 Dropout 和 BatchNorm 切到评估模式；C eval 控制模块在训练/评估阶段的行为，no_grad 控制当前计算是否被 Autograd 记录；D 两者作用完全相同。
3. 填空三行：`optimizer.______()`、`loss.______()`、`optimizer.______()`，分别清理旧梯度、算当前 loss 对参数的梯度、真正修改参数。
4. 用 Adam 训练，希望中断后尽可能从原状态继续，checkpoint 最该保存哪组？A 只 `model.state_dict()`；B `model.state_dict()` + `optimizer.state_dict()` + 当前训练进度（如 epoch）；C 只 `optimizer.state_dict()`；D 只训练集和每轮 loss。
5. 代码题：自定义 Module 里 `self.tensor = torch.randn(2, 2, requires_grad=True)`、`self.param = nn.Parameter(torch.randn(2, 2))`，`[name for name, _ in model.named_parameters()]` 输出什么？为什么只有一个被找到？

<details>
<summary>参考答案与讲解</summary>

1. **`__len__()`；`__getitem__()`；mini-batch**。Dataset 定义"有多少样本、怎么按下标取"，DataLoader 负责取多个样本拼成 batch。
2. **C**。eval 切的是模块行为（关 Dropout 随机丢弃、让 BatchNorm 用评估统计量），它不关自动微分；no_grad 控制是否记录计算图。验证时通常两句一起用。
3. **`zero_grad`；`backward`；`step`**。PyTorch 梯度默认累加，所以先清、再算、最后改。
4. **B**。只推理只存模型参数够；续训还要优化器内部状态（Adam 的一阶矩、二阶矩）和训练进度，否则优化轨迹会变。
5. 输出 **`['param']`**。普通 Tensor 即使 `requires_grad=True` 也不会因为被赋值给 Module 属性就自动注册成参数；`nn.Parameter` 会被自动注册，所以能被 `parameters()` / `named_parameters()` 找到并交给优化器。

</details>

---

# 学完这两章，你应该能回答

1. 神经网络本质是什么？"可学习"具体指什么？
2. 为什么要用损失函数？回归和分类用的损失有什么不同？
3. 梯度是什么？为什么反向传播比"对每个参数单独求导"高效？
4. 反向传播会修改参数吗？真正修改参数的是谁？
5. 学习率太大或太小分别会怎样？
6. 为什么高维空间里"梯度为 0"不等于"掉进局部极小值"？
7. PyTorch 怎么知道梯度该往哪传？`requires_grad`、`grad_fn`、叶子张量分别是什么？
8. `no_grad()` 和 `inference_mode()` 的区别？`model.eval()` 和 `no_grad()` 的区别？
9. `Dataset` 和 `DataLoader` 各管什么？`collate_fn`、`num_workers`、`pin_memory` 分别解决什么问题？
10. `nn.Parameter` 和 buffer 有什么不同？`state_dict` 存的是什么？续训为什么要一起存优化器状态？

答不上来的，回到对应小节再看一遍；能答上来，就可以进第 3 章（多层感知机，会用 NumPy 手写一遍反向传播，再和 PyTorch 对照）。

# 下一章预告（Ch3）

第 3 章会把前两章的东西合起来做一件具体的事：先不用框架，用 NumPy 从零搭一个 MLP 并手写 backward，再用梯度检查（数值梯度 vs 手写梯度）验证写没写对，最后用 `nn.Module` 重新实现一遍。1.2 里说"分类用交叉熵"，第 3 章会讲它具体怎么算。

