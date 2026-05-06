# 如何把这个项目放到 GitHub

## 推荐仓库名

可以使用以下任意一个：

- `gw-lensing-pair-classifier`
- `PI-ResNet-GW-Lensing`
- `strong-lensing-gw-prescreening`

如果你的论文主模型叫 PI-ResNet，我更推荐：

```text
PI-ResNet-GW-Lensing
```

## 第一步：在 GitHub 网页创建空仓库

1. 登录 GitHub。
2. 右上角点击 `+`。
3. 选择 `New repository`。
4. Repository name 填：`PI-ResNet-GW-Lensing`。
5. 建议先选 `Public`，因为投稿后审稿人更容易访问。
6. 不要勾选 `Add a README file`，因为本地仓库已经有 README。
7. 点击 `Create repository`。

## 第二步：本地上传

在本地解压本仓库压缩包，然后进入项目目录：

```bash
cd gw-lensing-pair-classifier
```

初始化 git：

```bash
git init
git add .
git commit -m "Initial reproducible code release"
```

连接远程仓库，注意把 `zqk-7k` 和仓库名换成你的真实 GitHub 用户名和仓库名：

```bash
git remote add origin https://github.com/zqk-7k/PI-ResNet-GW-Lensing.git
git branch -M main
git push -u origin main
```

## 第三步：不要上传大数据

`.gitignore` 已经排除了：

- `data/`
- `runs/`
- `checkpoints/`
- `*.npy`
- `*.pt`
- `*.pth`
- `*.h5`

这些数据应单独放到 Zenodo、OSF、Google Drive 或实验室服务器中。投稿时建议使用 Zenodo，这样可以获得 DOI。

## 第四步：给 APJS 审稿人看的版本

建议 GitHub README 中至少保留这些信息：

1. 环境安装方式；
2. 数据生成命令；
3. 训练命令；
4. 每个配置文件对应论文哪一组实验；
5. 数据和模型权重下载链接；
6. 论文引用方式。

## 第五步：打 release

代码稳定后，在 GitHub 页面：

1. 点击右侧 `Releases`；
2. 点击 `Draft a new release`；
3. Tag 填 `v1.0.0`；
4. Release title 填 `APJS submission code release`；
5. 发布。

然后你可以把这个 release 归档到 Zenodo，获得软件 DOI。
