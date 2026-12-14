# Jetstream2 设置与跑实验清单（CSCI 567 Final Project）

按课程 guide（github.com/Saipraneet/jetstream2-guide 的 README.md）的顺序整理，加上我们 Mac 上要绕的坑和我们项目自己的命令。

状态标记：✅ 已完成　⏳ 等别人处理　⬜ 还没做

更新时间：2026-11-18

## 0. 预算规则（先读）

全组 10,000 SU（credits），整学期，用完不补。机器只要存在就扣钱，不管有没有在算，只有 `js2 stop`（shelve）之后才停止计费。

| flavor | 显存 | SU / 小时 | 10,000 SU 能用 | 适合 |
|---|---|---|---|---|
| a100-10（默认） | 10 GB | 16 | 约 625 小时 | 开发、调试；**我们的模型（约 10M 参数）全程用它就够** |
| a100-20 | 20 GB | 32 | 约 312 小时 | — |
| a100 | 40 GB | 64 | 约 156 小时 | 只有测速发现 a100-10 太慢时才考虑 |
| h100 | 80 GB | 128 | 约 78 小时 | 用不到 |

三条铁律：

- 离开电脑前一定 `js2 stop`。忘关一台整卡 A100 过一晚就是 1,500 SU。
- 有任务在 tmux 里跑的时候不要 `js2 stop`，shelve 会把机器冻住。
- 助教会自动 shelve「GPU 0% 且没人登录」持续两小时的机器，但不要依赖这个。

## 1. 一次性设置（每个组员都要做）

### 1.1 ACCESS 账号

- ✅ 在 identity.access-ci.org/new-user 注册（选 USC，用 NetID 登录）。我的 ACCESS ID：`klai6`
- ✅ 把 ACCESS ID 填进 Piazza 上的 Google Form
- ✅ TA 已把我加进课程 allocation（项目 CIS262089），Exosphere 里能看到（11/18 确认）

怎么确认已激活：登录 jetstream2.exosphere.app，能看到并选中 CIS262089 这个 allocation 就是好了。

### 1.2 下载云端凭证 clouds.yaml

- ✅ 登录 jetstream2.exosphere.app，选课程 allocation
- ✅ 点 allocation 页面里的「Credentials」卡片，再点「clouds.yaml」链接下载。Exosphere 在下载时自动创建 application credential，没有单独的 Create 按钮（11/18 完成，cloud 名是 CIS262089_IU）。过期时间在 1.5 里检查
- ✅ 保存到 `~/.config/openstack/clouds.yaml`（已移出 git 仓库，权限 600）

```bash
mkdir -p ~/.config/openstack
mv ~/Downloads/clouds.yaml ~/.config/openstack/clouds.yaml
chmod 600 ~/.config/openstack/clouds.yaml
```

这个文件等同于密码，**绝对不要提交到 git**。

### 1.3 SSH key

- ✅ 生成 key（11/18 完成，`~/.ssh/id_ed25519`）

```bash
ssh-keygen -t ed25519      # 每个提示直接回车
cat ~/.ssh/id_ed25519.pub  # 复制输出的这一整行
```

- ✅ 在 Exosphere 上传公钥（Create → SSH Public Key），名字是 `kaijielai-mac`，指纹已和本机核对一致（11/18）

### 1.4 安装 js2 小工具

- ✅ 克隆 guide 并安装（11/18 完成；clone 在 `~/USC Course/jetstream2-guide`，不要移动或删除，`~/bin/js2` 指向这里）。**我们的 Mac 要用下面这个改过的命令**，直接跑 `./install.sh` 会在第 3 步报错（系统的 Homebrew Python 3.14 没有 PyYAML，已验证）。把它自己建的 venv 放到 PATH 最前面就能绕过去。

```bash
git clone https://github.com/Saipraneet/jetstream2-guide.git ~/jetstream2-guide
cd ~/jetstream2-guide
PATH="$HOME/.venvs/openstack-client/bin:$PATH" ./install.sh
```

- ⬜ 把 `~/bin` 加进 PATH（本机目前没有，已检查）

```bash
echo 'export PATH="$HOME/bin:$PATH"' >> ~/.zshrc
source ~/.zshrc
```

- ✅ 打开 `~/.jetstream2/js2.conf`，把 `KEY_NAME` 改成 1.3 里起的名字，保留引号：`KEY_NAME="kaijielai-mac"`

### 1.5 检查

- ✅ 运行 `js2 list`，打印出一张空表（或者组里已有的机器）就说明装好了，不应该报错
- ✅ 已查 credential 过期时间：Expires At = None，不会过期（11/18）

## 2. 第一次开机（全组只需要一个人做，约 2 SU）

**全组只能有一个人运行 `js2 launch`**，一组只有一台机器。先在组里说好由谁来开。注意：11/18 看到全班共享的 volume 配额已满（10 of 10），js2 launch 默认要新建一块磁盘，很可能失败。launch 之前先问组员有没有人已经开过机器；如果没有，先在 Piazza 的 compute 文件夹问 TA。

```bash
js2 launch ltsf      # 创建 GPU 机器 "ltsf"，默认 a100-10 + 100 GB 磁盘，约 3 分钟
js2 setup ltsf       # 安装 Python、PyTorch、pandas、scikit-learn、JupyterLab 等，约 5 分钟
js2 ssh ltsf         # 登录到 GPU 机器
```

登录后在 GPU 机器上运行：

```bash
source /workspace/env.sh   # 激活环境，每次登录都要做
nvidia-smi                 # 能看到 GPU
python -c "import torch; print(torch.cuda.is_available())"   # 应该打印 True
exit                       # 回到自己电脑
```

然后**马上**：

```bash
js2 stop ltsf              # shelve，停止计费；磁盘、文件、环境都保留
```

- ⬜ launch　⬜ setup　⬜ 验证 GPU　⬜ stop

### 让组员也能登录

开机的人登录机器后，把其他组员的公钥（他们各自 `~/.ssh/id_ed25519.pub` 的内容）追加进去：

```bash
js2 ssh ltsf
echo "ssh-ed25519 AAAA... 组员的公钥" >> ~/.ssh/authorized_keys
```

之后所有人都可以 `js2 start / stop / ssh` 这台机器。谁在用机器要在群里说一声，避免别人把正在跑的任务 shelve 掉。

## 3. 之后每一次使用

通用流程（guide 原文）：

```bash
js2 start ltsf          # 约 1 分钟，一切和上次一样
js2 push-code ltsf      # 把本机代码传上去
js2 ssh ltsf            # 登录，source /workspace/env.sh，跑代码
js2 pull-results ltsf   # 把结果拉回本机
js2 stop ltsf           # shelve！
```

要点：

- `push-code` 只上传 `.py .sh .md .txt .toml .cfg .yaml .yml`，`pull-results` 只拉其他文件，两个方向互不覆盖
- 结果存成 `.json .csv .log`，不要用 `.txt`（`.txt` 被当成代码，拉不回来）
- 机器上只往 `/workspace` 下面写东西，其他地方磁盘几乎是满的

### 3.1 我们项目的具体命令

**在本机**，先进入项目目录再 push：

```bash
cd ~/"USC Course/CSCI567/FinalProject"
js2 start ltsf
js2 push-code ltsf      # 上传到 /workspace/FinalProject，包括打过补丁的 LTSF-Linear
js2 ssh ltsf
```

**在 GPU 机器上**：

```bash
source /workspace/env.sh
cd /workspace/FinalProject/code
bash download_data.sh ETTh1 electricity traffic   # csv 不会被 push，在机器上直接下载
ln -sfn ../dataset LTSF-Linear/dataset
cd LTSF-Linear
tmux new -s exp

# 第 1 步：测速（每个模型跑 1 个 epoch，L = 96 和 336）
bash ../scripts/time_transformer.sh
DATA=electricity bash ../scripts/time_transformer.sh
cat logs/timing/summary.txt          # 把秒数填进 ImplementationCode/notes/compute_estimate.md

# 第 2 步：主实验 A（先 1 个 seed）
SEED=2021 bash ../patches/Formers_LookBackWindow_fixed.sh

# 按 Ctrl-b 再按 d 离开 tmux，任务在后台继续跑
```

**回到本机**：

```bash
js2 pull-results ltsf code/LTSF-Linear/logs/   # 只拉 log；整目录拉会把几百 MB 的 csv 也拉回来
js2 stop ltsf                                  # 确认任务跑完再 stop
```

checkpoint 已经改为存到 `/workspace/ckpt/`，在项目目录之外，不会被 `pull-results` 拉回来。

- ⬜ 测速　⬜ 填 compute_estimate.md　⬜ 主实验 A（seed 2021）　⬜ seed 1、2

## 4. 跑长任务：用 tmux

关电脑或断网时普通 SSH 会断，任务也会跟着死。长任务一律放 tmux：

```bash
js2 ssh ltsf
tmux new -s exp               # 新开一个会话
# ... 跑任务 ...
# Ctrl-b 然后 d：离开但不停止
```

之后回来看：

```bash
js2 ssh ltsf
tmux attach -t exp            # 回到会话
tail -f /workspace/FinalProject/code/LTSF-Linear/logs/LookBackWindow/*.log
```

确认 tmux 里的任务跑完了，再 `js2 stop`。

## 5. JupyterLab（可选）

`js2 setup` 已经装了 JupyterLab。探索数据可以用 notebook，训练还是用 tmux 跑脚本。启动和建隧道的命令见 guide 的 docs/reference.md「JupyterLab」一节。

## 6. 项目结束时

```bash
js2 pull-results ltsf     # 确认需要的东西都在本机
js2 finish ltsf           # 删除机器（会先检查结果）；磁盘保留
js2 vol delete ltsf-vol   # 确定不需要后再删磁盘
```

- ⬜ 最终报告里致谢 NSF ACCESS 和 Jetstream2（Indiana University），Piazza 上要求的

## 7. 出问题怎么办

| 现象 | 处理 |
|---|---|
| `js2: command not found` | 用 `~/bin/js2`，或检查 1.4 的 PATH 那一步 |
| 「authentication」或「no OS_CLOUD」 | clouds.yaml 缺失或过期，重做 1.2，再重跑 1.4 的安装命令 |
| install.sh 报 `No module named 'yaml'` | 没用 1.4 里带 PATH 前缀的那条命令 |
| `js2 launch` 卡在「waiting for SSH」15 分钟 | `KEY_NAME` 写错了：`js2 kill ltsf`，改 `~/.jetstream2/js2.conf`，重新 launch |
| 「flavor not available」 | 这个规格的 GPU 都被占了，换一个规格或稍后再试 |
| CUDA out of memory | 减小 batch；或 `js2 kill ltsf` 后 `js2 launch ltsf a100 ltsf-vol`（复用原磁盘换 40 GB 卡） |
| 「No space left on device」 | 写到了 `/workspace` 之外，或磁盘被旧 checkpoint 占满（清理 `/workspace/ckpt/`） |
| `push-code` 报 rsync 错误 | Mac 自带的是 openrsync，运行 `brew install rsync` 换成 GNU rsync |
| 其他 | 在 Piazza 的 compute 文件夹发帖，附上 `js2 list` 的输出和完整报错；或周五 discussion（4:30–5:20pm，SGM 124） |

## 8. 项目这边已经准备好的

- ✅ 本机复现 DLinear（ETTh1，L = 336，4 个预测长度 + 3 个 seed），结果和论文对得上
- ✅ 修好的 look-back 实验脚本 `ImplementationCode/code/patches/Formers_LookBackWindow_fixed.sh`
- ✅ 测速脚本 `ImplementationCode/code/scripts/time_transformer.sh`（也有 Colab 版 `ImplementationCode/code/time_transformer.ipynb`）
- ✅ 为 Jetstream2 调整脚本：checkpoint 存到 `/workspace/ckpt/`、`num_workers` 设为 4、`download_data.sh` 兼容 Mac 自带的 bash 3.2
