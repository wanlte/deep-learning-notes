---
title: 深度学习笔记 Ch1–Ch2 整理
source: https://datawhalechina.github.io/deep-learning-notes/zh/
repo: https://github.com/datawhalechina/deep-learning-notes
tags: [深度学习, PyTorch, 笔记, Datawhale]
created: 2026-12-19
---

# 深度学习笔记 Ch1–Ch2 整理

来源：Datawhale《深度学习笔记》（作者 jshn9515），中文在线版见 https://datawhalechina.github.io/deep-learning-notes/zh/ 。本篇按原文 1.1–1.6、2.1–2.8 的顺序整理，只做压缩和归纳，不改原文结论。

## 先抓住一条主线

前两章其实只讲清楚一件事：**一次训练是怎么跑完的**。

$$
\text{Forward} \rightarrow \text{Loss} \rightarrow \text{Backward} \rightarrow \text{Update}
$$

| 步骤 | 回答的问题 | 第一章的概念 | 第二章的 PyTorch 实现 |
|---|---|---|---|
| Forward | 模型现在预测什么 | 前向传播、计算图 | `model(X)` |
| Loss | 错了多少 | 损失函数 | `loss_fn(logits, y)` |
| Backward | 每个参数往哪改 | 梯度、反向传播、链式法则 | `loss.backward()` |
| Update | 真正把参数改掉 | 梯度下降 | `optimizer.step()` |

后面学 MLP、CNN、Transformer、大模型，这四步都不变，变的只是模型结构、损失函数和优化器。

---

# Chapter 1 深度学习简介

## 1.1 神经网络：一个可学习的函数

**核心定义**：机器学习就是在找映射 $y=f(x)$；神经网络是一类**参数化函数** $\hat{y}=f(x;\theta)$。三个关键词：函数、参数化、可学习。

- 参数 $\theta$ 决定函数的行为，训练就是不断调 $\theta$，让输出接近目标。
- "可学习"不是模型理解了什么，而是**参数迭代优化**：初始化 → 预测 → 算偏差 → 调参数 → 重复。
- 为什么不用普通函数：图像、文本这类任务输入维度极高（如 224×224×3 = 150528）、关系非线性、模式多层次，手写规则或简单函数表达不了。
- 为什么叫"网络"：它由许多简单变换单元按层连接组合而成，不是不可分割的整体。灵感来自生物神经元，但只是借用结构理念。
- "深度"不只是层数多，而是**分层组织信息**：浅层认边缘纹理，中层组局部形状，深层整合成物体。
  $$
  \hat{y}=f_L(f_{L-1}(\cdots f_2(f_1(x))\cdots))
  $$
- 模型学到的不是"看到 A 就输出 B"的规则，而是**一组参数配置**。所以它会犯看起来很蠢的错误（柴犬 vs 面包）。这也为后面的过拟合、泛化埋下伏笔。

## 1.2 损失函数：模型如何知道自己错了多少

**要分清两个符号**：$y$ 是真实目标，$\hat{y}$ 是模型预测。

- 最简单的损失：$L(\hat{y},y)=(\hat{y}-y)^2$。取平方是为了不让正负误差互相抵消。
- 关键视角：损失表面是在比较预测和真实值，本质上是**参数 $\theta$ 的函数**，所以训练目标可以写成
  $$
  \min_\theta L(f(x;\theta),y)
  $$
- 任务不同，损失不同：回归常用均方误差
  $$
  L_{\text{MSE}}=\frac{1}{N}\sum_{i=1}^{N}(\hat{y}_i-y_i)^2
  $$
  分类常用交叉熵（具体怎么算，第 3 章 MLP 讲）。选损失函数 = 告诉模型"什么样的预测算好"。
- 单个样本的损失 $L_i$ 要汇总成整个数据集的目标：
  $$
  J(\theta)=\frac{1}{N}\sum_{i=1}^{N}L(f(x_i;\theta),y_i)
  $$
  实际训练按 batch 取平均：$L_{\text{batch}}=\frac{1}{B}\sum_{i=1}^{B}L_i$。
- 本节留下的坑：只知道 loss 是 10，并不知道参数该调大还是调小 → 需要**梯度**。

## 1.3 前向传播、反向传播与计算图

**梯度** = 损失对所有参数的偏导数放在一起：

$$
\nabla_\theta L=\left(\frac{\partial L}{\partial w_1},\frac{\partial L}{\partial w_2},\ldots,\frac{\partial L}{\partial w_n}\right)
$$

导数符号的意义：$\frac{dL}{dw}>0$ 说明增大 $w$ 会让损失变大；$<0$ 说明增大 $w$ 会让损失变小。绝对值反映敏感程度。

**计算图**就是把复杂函数拆成基本运算。例：$\hat{y}=wx+b$，$L=(\hat{y}-y)^2$ 拆成

$$
a=wx,\quad \hat{y}=a+b,\quad e=\hat{y}-y,\quad L=e^2
$$

于是 $w$ 影响损失的路径是 $w\to a\to \hat{y}\to e\to L$。

**前向传播**（取 $x=2,w=3,b=1,y=5$）：$a=6\to\hat{y}=7\to e=2\to L=4$。注意前向还要**保留中间量**，比如算 $\frac{\partial L}{\partial e}=2e$ 时要用到 $e$ 的值。

**反向传播**用链式法则从后往前：

$$
\frac{\partial L}{\partial w}=\frac{\partial L}{\partial e}\frac{\partial e}{\partial \hat{y}}\frac{\partial \hat{y}}{\partial a}\frac{\partial a}{\partial w}=2e\cdot1\cdot1\cdot x=8
$$

$$
\frac{\partial L}{\partial b}=\frac{\partial L}{\partial e}\frac{\partial e}{\partial \hat{y}}\frac{\partial \hat{y}}{\partial b}=2e=4
$$

可以记成一句话：**上游梯度 × 局部导数 = 传给前一个节点的梯度**。

三个要点：

1. 反向传播高效，是因为**中间梯度能复用**。$w$ 和 $b$ 都要经过 $\hat{y}$、$e$，$\frac{\partial L}{\partial e}$ 算一次就够，不必每个参数从头展开。它本质是反向模式自动微分，适合"一个标量损失 + 大量参数"。
2. 一个变量通过多条路径影响损失时，各路径梯度要**相加**（例如 $L=w^2+3w$ 时 $\frac{dL}{dw}=2w+3$）。
3. 反向传播只算梯度，**不会自动改参数**。更新是优化器的事：
   $$
   \theta_{\text{new}}=\theta-\eta\nabla_\theta L
   $$
   用上面的数、$\eta=0.1$：$w=2.2$，$b=0.6$，重新前向得 $\hat{y}=5$，$L=0$。真实训练当然不会一步到位。

**自动微分**既不是有限差分近似，也不是把整个网络展开成符号公式再求导，而是：把计算拆成框架认识的基本操作，每个操作只知道自己的局部导数，反向时按计算图用链式法则串起来。PyTorch 的 `autograd` 就是干这个的。

## 1.4 梯度下降：从梯度到参数更新

**为什么负梯度方向能降 loss**（局部线性近似）：

$$
L(\theta+\Delta\theta)\approx L(\theta)+\nabla_\theta L^{T}\Delta\theta
$$

取 $\Delta\theta=-\eta\nabla_\theta L$，则

$$
L(\theta+\Delta\theta)\approx L(\theta)-\eta\|\nabla_\theta L\|^2\lesssim L(\theta)
$$

前提是 $\eta$ 足够小，因为梯度只描述**局部**趋势。

**学习率决定走多远**。以 $L(\theta)=\theta^2$ 为例，$\theta_{t+1}=(1-2\eta)\theta_t$：$0<\eta<1$ 时参数逐渐靠近 0；$\eta>1$ 时 $|1-2\eta|>1$，参数越来越大，loss 发散。太小走得慢，太大局部近似失效、来回震荡甚至发散，所以它是最重要的超参数之一。

**Backward 和 Update 是两件事**：backward 算"应该怎么改"，update 才"把参数改掉"。所以 PyTorch 里是

```python
loss.backward()   # 算梯度
optimizer.step()  # 改参数
```

训练就是重复：$\theta^{(0)}\to\theta^{(1)}\to\theta^{(2)}\to\cdots$，希望 $L(\theta^{(0)})>L(\theta^{(1)})>\cdots$。实际用 mini-batch 和复杂优化器时 loss 会波动，但目标不变。

## 1.5 为什么神经网络能够被训练

这一节不教新步骤，而是回答：几百万、几十亿参数的非凸问题，为什么梯度方法真的能训出来？

1. **别用二维山谷图想象 loss landscape**。$d$ 个参数对应 $L:\mathbb{R}^d\to\mathbb{R}$，我们看到的二维图只是切片。梯度为 0 只说明是临界点，要看 Hessian $H=\nabla^2L(\theta)$ 的特征值才能分清：

   | 临界点 | Hessian | 直觉 |
   |---|---|---|
   | 局部极小值 | 所有方向向上弯 | 往哪走 loss 都上升 |
   | 局部极大值 | 所有方向向下弯 | 往哪走 loss 都下降 |
   | 鞍点 | 有的方向向上、有的向下 | 某些方向像谷底，另一些方向还能降 |

   高维下只要有一个方向曲率为负就还能离开，所以"到处是坏的局部极小值"并不是唯一图景。但也别推出"高维就没有局部极小值"这种过强结论。

2. **过参数化**：参数自由度远多于约束时，能拟合数据的参数配置不是唯一一点，而可能是一整片区域。例如 $\theta_1+\theta_2=1$ 有无穷多解。训练更像"进入某个足够好的低损失区域"，而不是"找到唯一最低点"。另外网络有**参数对称性**（交换两个等价神经元及其连接，函数不变），所以"唯一最优参数"这个概念本身就不重要。代价是算力、显存和数据需求都更高。

3. **SGD 的随机性**：mini-batch 梯度
   $$
   g_B=\nabla_\theta\frac{1}{|B|}\sum_{i\in B}L_i(\theta)\neq\nabla_\theta L(\theta)
   $$
   是完整梯度的带噪估计。轨迹更像"总体向下 + 持续抖动"。在平坦区域或鞍点附近，这种扰动有时帮参数离开原地，但不保证逃离所有鞍点，也不保证找到全局最优。这也是为什么同样模型、同样数据，只要初始化或 batch 顺序不同，最终参数就不同，但函数可能同样好。

4. **流形假设**：真实数据虽然表示在高维空间，但有效数据往往集中在低维结构附近（自然图像只占像素空间的极小部分）。它讲的是**输入空间**的结构，和第 2 点的**参数空间**解结构是两件事。它也不是已被严格证明的定理。

5. **优化 ≠ 泛化**。上面只解释了"为什么训练 loss 能降下来"。参数量远大于样本数的网络完全有能力记住训练集，为什么它在没见过数据上也有效？数据分布、网络结构的归纳偏置、优化器的隐式偏置、正则化、数据增强、模型规模都有份，至今没有统一答案。

## 1.6 练习题（先自己做，再看答案）

1. 填空：$\theta$ 表示模型的 ______；训练过程本质是调整 $\theta$ 使训练损失尽可能 ______。
2. 关于反向传播和参数更新，正确的是 A/B/C/D 哪个？（选项大意：A 反向传播会自动改参数；B 反向传播算梯度、更新规则改参数；C 前向完成参数自动更新；D 梯度下降算梯度、反向传播选学习率）
3. 高维损失地形中某点梯度为 0，正确的是？（A 全局最小；B 局部最小；C 可能是极小、极大或鞍点，要看曲率；D 梯度下降失效）
4. 代码题：$\theta=5$，$lr=0.1$，$L=(\theta-3)^2$，做一次更新，打印 theta、loss1、loss2，并解释为什么 theta 会靠近 3。

<details>
<summary>参考答案</summary>

1. 参数；减小。
2. B。反向传播只算梯度，不改参数。
3. C。梯度为 0 只是临界点，要结合 Hessian 判断。
4. 输出 4.6 / 4.0 / 2.56。梯度 $2(\theta-3)=4>0$，说明增大 $\theta$ 会让 loss 变大，于是 $\theta\leftarrow5-0.1\times4=4.6$，loss 从 4.0 降到 2.56。

</details>

---

# Chapter 2 PyTorch 入门

第二章是把第一章的概念落到 PyTorch 上，顺序是：梯度怎么算 → 什么时候不记录 → 数据怎么进来 → 模型怎么组织 → 参数怎么更新 → 怎么串成训练循环 → 中断后怎么续。

## 2.1 自动微分：前向记账，反向回溯

PyTorch 不是先推导出巨大的符号表达式再求导，而是**前向传播时顺手记账，反向传播时沿着账本回溯**。

以 $z=\sin(x\cdot y)$ 为例：

```python
x = torch.arange(1.0, 5.0, requires_grad=True)
y = torch.arange(5.0, 9.0, requires_grad=True)
q = x.dot(y)
z = q.sin()
z.backward()
```

- `requires_grad=True` 是声明"这个张量要被追责"。结果张量自动带上 `grad_fn`（`SinBackward0`、`DotBackward0`），叶子节点 `x`、`y` 的 `grad_fn` 是 `None`。
- **可求导 ≠ 已经有梯度**：调用 `backward()` 之前 `x.grad` 是 `None`，不是 0。
- 回溯链：`z → SinBackward0 → DotBackward0 → x/y`，每个需要梯度的叶子前都有一个 `AccumulateGrad`，负责把梯度累加进 `.grad`。可以用 `grad_fn.next_functions` 看到这条链。
- 验证：$\frac{\partial z}{\partial x}=\cos(q)\cdot y$，$\frac{\partial z}{\partial y}=\cos(q)\cdot x$。

**非标量不能直接 backward()**。标量默认从 $\frac{\partial z}{\partial z}=1$ 开始，没有歧义；矩阵 `Z` 要问"对哪个方向求"，必须显式给上游梯度：

```python
Z.backward(gradient=torch.ones_like(Z))   # 等价于 Z.sum().backward()
```

这也是为什么损失函数都设计成标量。

**高阶导数**：`backward()` 是为训练设计的（梯度累加进 `.grad`、默认释放图）。要"对梯度再求导"，用 `torch.autograd.grad(..., create_graph=True)`，让求导过程本身也进计算图；要在同一张图上多次反传则加 `retain_graph=True`。更常见的做法是重新前向一次拿一张新图。

**VJP 与 JVP**：一般函数的导数是 Jacobian $J=\frac{\partial f}{\partial x}\in\mathbb{R}^{m\times n}$，但 $m,n$ 很大时显式构造不划算，所以实际算的是 Jacobian 与向量的乘积。

| 模式 | 算的是 | 适合 |
|---|---|---|
| 反向模式（VJP） | $v^\top J\in\mathbb{R}^n$ | 输出维度小、输入维度大，如神经网络训练（标量 loss + 大量参数） |
| 正向模式（JVP） | $Ju\in\mathbb{R}^m$ | 输入维度小、输出维度大，如科学计算、敏感性分析 |

**四个常见坑**：

1. 默认反传一次后释放计算图，重复 `backward()` 报错 → `retain_graph=True`。
2. `.grad` 默认**累加**而不是覆盖 → 训练循环里要 `zero_grad()`。
3. 只有叶子节点存梯度，中间节点 `.grad` 是 `None`（并有 UserWarning）→ 调试时用 `retain_grad()`。
4. 原地操作（`add_()`、`relu_()`）可能破坏反传需要的中间信息，对需要梯度的叶子做原地修改会直接报错。

## 2.2 梯度模式：控制计算图要不要记

一句话区分：

- `requires_grad` 是**张量的属性**：它有没有资格被追踪；
- `no_grad()` / `enable_grad()` / `set_grad_enabled()` 是**上下文状态**：这段代码现在记不记录。

要点：

- 默认模式下，只要计算依赖了任何需要梯度的张量，结果就进计算图。`nn.Linear` 的参数默认 `requires_grad=True`，所以 `model(x)` 的输出会被追踪。
- `with torch.no_grad():` 里计算照常执行，但结果没有 `grad_fn`，后续基于它的计算也不再被追踪，`.backward()` 会报 RuntimeError。它**不改张量自己的 `requires_grad`**，出块后恢复；块里创建的张量之后仍可 `requires_grad_()`。
- 梯度模式可以嵌套，像栈一样进出恢复。外层 `no_grad()`、内层临时 `enable_grad()` 的场景：调试推理代码时想看某中间量对输入的梯度。
- `torch.set_grad_enabled(training)` 用一个布尔值统一控制训练/验证分支，是最通用的写法。
- `torch.inference_mode()`（PyTorch 1.9 引入）更激进：产生的**推理张量**从一开始就不参与 Autograd，之后也不能再 `requires_grad_()`。更快更省内存，但语义是"永远不参与反传"。官方验证示例通常仍用 `no_grad()`，纯推理/部署才用 `inference_mode()`。

## 2.3 数据加载：Dataset、DataLoader 与批处理

手写切片能跑，但打乱、最后一个不满的 batch、图片文件、变长样本、GPU 等 CPU 这些问题都要自己管，这就是**数据管道**。

```text
Dataset:    index -> sample
DataLoader: samples -> batch
```

**Dataset**（map-style）只需回答两个问题：有多少样本（`__len__`）、给下标怎么取（`__getitem__`）。纯张量直接用内置 `TensorDataset`；图片、文本就在 `__getitem__` 里读文件、做预处理、返回标签。

**DataLoader** 负责取样本、拼 batch、按 `shuffle=True` 每 epoch 打乱。常用参数：

| 参数 | 作用 | 建议 |
|---|---|---|
| `batch_size` | 每个 mini-batch 多少样本 | 常规 32/64/128 |
| `shuffle` | 每 epoch 是否打乱 | 训练集 True，验证/测试 False |
| `collate_fn` | 多个样本怎么拼成 batch | 形状一致用默认；变长序列、目标检测、多模态要自己写（如 padding 到 batch 内最大长度并返回 lengths） |
| `num_workers` | 是否用子进程提前加载 | 先 0 跑通，再试 2/4/8；不是越大越好 |
| `persistent_workers` | worker 是否跨 epoch 保留 | 只在 `num_workers>0` 时有意义；epoch 多、worker 启动慢时开 |
| `pin_memory` | batch 是否放进锁页内存 | CUDA 训练常开，配合 `.to(device, non_blocking=True)`；CPU 训练没必要 |

`num_workers` 的三个副作用：内存开销（每个 worker 持有 dataset 副本）、调试困难（报错只显示 "DataLoader worker exited unexpectedly"，此时先改回 0）、跨平台差异（Linux 用 fork，启动快；Windows 用 spawn，子进程重新导入脚本，必须把入口放进 `if __name__ == '__main__':`，且 dataset、`collate_fn` 要可序列化）。**在 Jupyter Notebook 里调试时不要用 `num_workers>0`**。

**IterableDataset** 实现 `__iter__` 而不是 `__getitem__`，适合流式数据、超大文件顺序扫描、在线生成样本。它不能靠 DataLoader 提前打乱（要自己实现 buffer shuffle），多 worker 时要用 `get_worker_info()` 手动分片，否则各 worker 会读到重复样本。

设备获取推荐用较新的 `torch.accelerator`（PyTorch 2.6 引入），比 `torch.device('cuda' if ... else 'cpu')` 更能适配 CUDA / XPU / MPS 等：

```python
device = torch.accelerator.current_accelerator(check_available=True)
if device is None:
    device = torch.device('cpu')
```

DataLoader 的参数不该背成模板，而要看瓶颈：没跑通 → `num_workers=0`；GPU 等数据 → 加 worker；CUDA 拷贝明显 → `pin_memory=True`；样本拼不起来 → 写 `collate_fn`。

## 2.4 nn.Module：组织模型、参数与状态

nn.Module 不只是"带 forward 的对象"，它是 PyTorch 组织**计算、参数、缓冲区和子模块**的基本容器。

- **自动注册**：把 `nn.Parameter` 赋值给 Module 属性，它就自动成为模型参数，`parameters()` 会递归找出所有参数。普通张量即使 `requires_grad=True` 也不会被注册（`BadLinear` 例子），优化器就拿不到它。也可用 `register_parameter('bias', None)` 显式声明"有这个位置但当前没有参数"。
- **调用方式**：写 `linear(x)` 而不是 `linear.forward(x)`，因为 `__call__` 内部还会处理 hooks 等逻辑。
- **nn.Module vs nn.functional**：前者带状态（持有参数、会被注册），后者是不保存状态的函数（参数要显式传）。`nn.Linear` 的 forward 内部本质就是 `F.linear(x, self.weight, self.bias)`。没有参数的操作用 `F.relu` 更轻；有训练/评估行为差异的（如 Dropout）写成 `nn.Dropout` 才能跟随 `train()/eval()` 切换。
- **Buffer**：属于模型状态、要保存加载、要跟着 `model.to(device)` 移动，但不该被优化器更新的张量，如 BatchNorm 的 running mean/var、预计算的位置编码表。用 `register_buffer()` 注册。`persistent=False` 的 buffer 仍会移动设备但**不进 `state_dict`**，适合可重新生成的缓存（如 causal mask）。

  | 类型 | 模型状态 | 被优化器更新 | 进 state_dict | 跟 `model.to(device)` |
  |---|---|---|---|---|
  | Parameter | 是 | 通常是 | 是 | 是 |
  | Buffer | 是 | 否 | 默认是 | 是 |

- **子模块嵌套**：Module 赋值给 Module 属性会自动注册，参数名里的点号表示层级（`fc1.weight`）。`children()` 只看直接子模块，`modules()` 递归。**放进普通 Python list/dict 不会被注册**，要用 `nn.ModuleList` / `nn.ModuleDict`；严格顺序执行可用 `nn.Sequential`。
- **state_dict**：名字到张量的字典，含所有 parameter 和 persistent buffer。`torch.save(model.state_dict(), 'model.pt')` 保存，`model.load_state_dict(torch.load('model.pt'))` 加载。核心思想：**模型结构由 Python 代码定义，模型状态由 state_dict 保存**。结构不匹配时会报错或返回 `IncompatibleKeys`（missing / unexpected keys）。
- **train() / eval() 控制模块行为**，不是控制是否记录计算图。Dropout 训练时随机丢弃、评估时直通；BatchNorm 训练时用当前 batch 统计量并更新 running stats、评估时用保存的统计量。`eval()` 等价于 `train(False)`，递归作用于所有子模块。所以验证时两句都要写：

  ```python
  model.eval()
  with torch.no_grad():   # 或纯推理用 torch.inference_mode()
      y_pred = model(x)
  ```

  养成习惯：训练 `model.train()`、评估 `model.eval()`，即使当前网络没有 Dropout/BN。
- **Lazy Module**（`nn.LazyLinear`、`nn.LazyConv2d`）：先不创建完整参数，第一次 forward 看到真实输入时再按形状初始化（参数类型是 `UninitializedParameter`，此时访问 `.size()` 会报错）。好处是不用手算卷积后的展平维度，如 28×28 输入经两次 `MaxPool2d(2)` 后 $16\times7\times7=784$ 自动得到。注意三点：初始化前不能依赖参数形状写逻辑；保存前先跑一次真实 batch；之后输入的相关维度必须和第一次一致。

## 2.5 优化器：从手动更新到参数组与状态

手动更新可行但问题一堆（清梯度、不同学习率、动量存哪、怎么存进度、大模型逐个更新慢），`torch.optim` 就是解决这些的。

最小训练步骤的三行：

```python
optimizer.zero_grad()   # 清旧梯度
loss.backward()         # 算梯度，写进 .grad
optimizer.step()        # 真正改参数
```

- **为什么必须 zero_grad**：`.grad` 默认累加。`w.grad` 连续两次 `backward()` 会从 2 变成 4。不清零，当前 batch 的梯度就混着前面的。但梯度累加有时是故意用的——**梯度累积**：4 个 mini-batch 各 `loss/4` 后 backward，最后只 `step()` 一次，等效大 batch。
- `zero_grad(set_to_none=True)` 是默认，把 `.grad` 置 `None`（"还没有梯度"，更省内存）；`set_to_none=False` 置 0（"有梯度，值为 0"）。注意如果代码假设 `.grad` 一定是张量，要留意这个区别。
- **参数组**：传给优化器的可以是字典列表，每组有自己的 lr、weight decay 等；没写的用构造函数默认值。典型用法是微调时 backbone 用小学习率、head 用大学习率；以及让 bias 和 norm 层参数不做 weight decay（`split_weight_decay_params`）。
- **优化器也有状态**：`optimizer.state_dict()` 里有 `state`（每个参数的内部状态）和 `param_groups`（配置）。AdamW 会出现 `step`、`exp_avg`、`exp_avg_sq`；带 momentum 的 SGD 有动量缓冲区。所以续训只存 `model.state_dict()` 不够，要一起存优化器状态。
- **foreach / fused**：不改变数学含义，只改执行方式。for-loop 逐张量更新，兼容性最好；foreach 打包成批操作，GPU 上通常更快但峰值显存可能更高；fused 把多个操作融进更少 kernel，可能最快但支持范围有限。默认让 PyTorch 自己选，性能调优时再手动指定。
- `optimizer.step()` **默认在 no_grad 下执行**，因为普通训练不关心"更新过程本身怎么求导"。元学习、可微优化这类场景才设 `differentiable=True`，代价是更多内存。

## 2.6 训练循环：把数据、模型和优化器连起来

这一节给的是后面反复用的**模板**，不是从零讲训练。

1. **固定随机种子**。随机性来源：参数初始化、数据集划分、DataLoader 打乱、Dropout、底层非确定性算子。`set_seed` 同时设 Python、NumPy、PyTorch，并可用 `torch.use_deterministic_algorithms` 尽量确定性。但固定种子只是"尽量可复现"，不同硬件、不同版本仍可能有细微差异。
2. **选设备**。用 `torch.accelerator.current_accelerator(check_available=True)`，没有就退回 CPU。记住一句话：**模型在哪里，数据就要在哪里**（`model.to(device)`、`X.to(device)`、`y.to(device)`）。
3. **数据**。MNIST + `random_split`；给 `random_split` 单独传一个 `Generator`，划分就不受前面随机操作影响。
4. **指标用 TorchMetrics**。手写 accuracy 只适合最简单情况，跨 batch 累积、分布式同步都麻烦。接口是 `update()` 累积、`compute()` 出结果、`reset()` 清状态。metric 是有状态的，**每个 epoch 开头要 reset**，训练和验证最好各用一份。
5. **train_one_epoch**：`model.train()` → `metric.reset()` → 每个 batch 搬数据、前向、算 loss、`zero_grad / backward / step`、`total_loss += loss.item()`、`metric.update(logits.detach(), y)` → 返回平均 loss 和指标。
6. **evaluate**：三个区别——`model.eval()`、不 backward 不 step、用 `torch.inference_mode()`。
7. **train_and_evaluate** 把多轮串起来，打印每轮 loss、指标、验证 loss、验证指标。

一个被作者明说的不严谨处：loss 按 batch 简单平均，最后一个不满的 batch 会带来误差；更严谨是按样本数加权，或 DataLoader 设 `drop_last=True`。模板为了简洁先这样。

模板**没有**覆盖的：混合精度、梯度裁剪、学习率调度器、checkpoint、多 GPU/多进程、profiling、`torch.compile`。

## 2.7 Checkpoint：中断训练后如何继续

- **只推理**：`torch.save(model.state_dict(), 'model.pt')`，之后重建同结构模型再 `load_state_dict`。够了。
- **要续训**：优化器状态（Adam 的一阶/二阶矩、SGD 的动量）不在 `model.state_dict()` 里，丢了训练轨迹就变了。最小 checkpoint：

  ```python
  checkpoint = {
      'epoch': epoch,
      'model': model.state_dict(),
      'optimizer': optimizer.state_dict(),
      'history': history,      # 可选
  }
  torch.save(checkpoint, path)
  ```

- **加载**要重建同样结构的模型和优化器，再分别 `load_state_dict`，然后**从 `epoch + 1` 继续**。两个细节：`map_location=device` 解决保存和加载设备不一致；`weights_only=True` 减少 pickle 反序列化的安全风险（只含张量和简单对象时可用，存了自定义类对象则不能），这也是推荐存 `state_dict` 而不是整个模型对象的原因。
- 只加载 model 不加载 optimizer 不是"错"，但优化器状态丢失，轨迹不再等价于从原地继续。加载预训练模型开始新任务时只加载模型就够了。
- 更完整的项目还会存：lr scheduler 状态、GradScaler（混合精度缩放因子）、global step、当前最好验证指标、实验配置、RNG 状态、DataLoader 状态（只有想在 epoch 中途恢复才重要）。

## 2.8 练习题

1. 填空：map-style `Dataset` 通常要实现 ______ 和 ______；`DataLoader` 的主要作用是把多个样本组织成 ______。
2. 关于 `model.eval()` 和 `torch.no_grad()`，正确的是？（A eval 会自动关 Autograd；B no_grad 会把 Dropout/BN 切到评估模式；C eval 控制模块行为、no_grad 控制是否被 Autograd 记录；D 完全一样）
3. 填空三行：`optimizer.______()`、`loss.______()`、`optimizer.______()`，分别清理旧梯度、算梯度、改参数。
4. 用 Adam 训练，想中断后尽量从原状态继续，checkpoint 最该存哪组？（A 只 model；B model + optimizer + epoch；C 只 optimizer；D 数据集和 loss）
5. 代码题：自定义 Module 里 `self.tensor = torch.randn(2,2, requires_grad=True)` 和 `self.param = nn.Parameter(torch.randn(2,2))`，`named_parameters()` 输出什么？为什么只有一个被找到？

<details>
<summary>参考答案</summary>

1. `__len__()`；`__getitem__()`；mini-batch。
2. C。eval 不关自动微分，no_grad 不改模块行为，验证时通常两句一起用。
3. `zero_grad`；`backward`；`step`。
4. B。推理只存模型参数够，续训还要优化器状态和训练进度。
5. 输出 `['param']`。普通 Tensor 即使 `requires_grad=True` 也不会因赋值给 Module 属性而自动注册成参数；`nn.Parameter` 会被自动注册，所以能被 `parameters()` / `named_parameters()` 找到并交给优化器。

</details>

---

# 容易混淆的几组概念

| 容易混 | 区别 |
|---|---|
| `requires_grad` vs `no_grad()` | 前者是张量属性（有没有资格被追踪），后者是上下文（这段代码记不记录） |
| `model.eval()` vs `torch.no_grad()` | 前者切模块行为（Dropout/BN），后者关计算图记录 |
| `no_grad()` vs `inference_mode()` | 前者暂时不记、之后还能回到自动微分；后者产生推理张量，永远不参与反传 |
| `loss.backward()` vs `optimizer.step()` | 前者算梯度写进 `.grad`，后者真正改参数 |
| Parameter vs Buffer | 都要保存和移动设备；前者被优化器更新，后者不更新 |
| `.grad` 累加 vs 覆盖 | 默认累加，所以要 `zero_grad()`；故意累加就是梯度累积 |
| 训练 loss 下降 vs 泛化 | 优化只解释"为什么能训"，泛化是另一个问题（1.5 末尾） |

# 怎么用这份整理

1. 先读"一条主线"那张表，把四步刻在脑子里，再按 1.1→1.5 顺序过概念。
2. 第二章按 2.1→2.7 读，每节都对着 `dnnl-notebooks` 里同名 `.ipynb` 跑一遍。2.6 的训练模板最值得手抄一遍，后面所有实验都复用。
3. 每章末尾的练习先自己答，再展开看答案；答不出的地方回到对应小节。
4. 1.5 是全章最"软"的一节（没有新步骤，只有直觉），第一遍读不懂可以先跳过，学完第 4 章优化算法后再回来。
