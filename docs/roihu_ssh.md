# Roihu GPU SSH 连接

更新日期：2026-11-23。当前远程平台为 Roihu，替代已退役的 Puhti。

## 当前账号和路径

| 项目 | 当前配置 |
| --- | --- |
| CSC 用户名 | `haoboyan` |
| CSC 项目 / Slurm account | `project_2022841` |
| GPU 登录节点 | `roihu-gpu.csc.fi` |
| 本机 GPU SSH 别名 | `roihu-gpu` |
| 远程代码目录 | `/scratch/project_2022841/deeplob_ttt` |
| ABM 数据目录 | `/scratch/project_2022841/ABM_Datasets` |
| 实验输出目标目录 | `/scratch/project_2022841/deeplob_ttt_outputs` |

本次固定 ABM 数据已部署至上述 ABM 目录；数据版本和校验信息见 `reference/dataset/`。
项目 ID 用于资源计费和存储路径，不是 SSH 用户名。

## 本机连接配置

本机 `/home/haobo/.ssh/config` 已配置：

```sshconfig
Host roihu-gpu
    HostName roihu-gpu.csc.fi
    User haoboyan
    IdentityFile ~/.ssh/id_ed25519_csc_haoboyan
    CertificateFile ~/.ssh/id_ed25519_csc_haoboyan-cert.pub
    IdentitiesOnly yes
    ServerAliveInterval 60
```

连接 GPU 登录节点：

```bash
ssh roihu-gpu
```

不使用别名时，显式指定密钥和证书：

```bash
ssh -i ~/.ssh/id_ed25519_csc_haoboyan \
  -o CertificateFile=~/.ssh/id_ed25519_csc_haoboyan-cert.pub \
  haoboyan@roihu-gpu.csc.fi
```

登录后检查身份与项目目录：

```bash
hostname
whoami
ls -ld /scratch/project_2022841
cd /scratch/project_2022841/deeplob_ttt
```

SSH 进入的是登录节点；训练和推理需通过 Slurm 申请 GPU，不能直接在登录节点运行重负载。
后续作业应使用 `#SBATCH --account=project_2022841`，GPU 分区及资源参数需要按 Roihu 实际配置选择。

## 公钥和证书

- 私钥：`/home/haobo/.ssh/id_ed25519_csc_haoboyan`，只保留在本机。
- 上传 MyCSC 的公钥：`/home/haobo/.ssh/id_ed25519_csc_haoboyan.pub`。
- SSH 证书：`/home/haobo/.ssh/id_ed25519_csc_haoboyan-cert.pub`。
- 密钥、证书均不应提交到本仓库。

Roihu 的 SSH 证书有效期为 24 小时，过期后：

1. 登录 MyCSC → Profile → SSH PUBLIC KEYS。
2. 找到上述公钥，点击三个点 → Sign and download SSH certificate。
3. 将下载的证书覆盖保存到上述证书路径；不需要重新生成密钥。

如果新证书仍下载为 `/home/haobo/下载/cert.pub`：

```bash
mv /home/haobo/下载/cert.pub ~/.ssh/id_ed25519_csc_haoboyan-cert.pub
chmod 600 ~/.ssh/id_ed25519_csc_haoboyan-cert.pub
ssh-keygen -L -f ~/.ssh/id_ed25519_csc_haoboyan-cert.pub
ssh roihu-gpu
```

账号所属项目须已启用 Roihu，用户须接受服务条款并完成要求的身份认证。

## 排障与迁移边界

- `Permission denied (publickey)`：检查证书是否过期、是否匹配密钥，以及账号服务权限。
- 连接超时：检查网络、DNS 和 VPN 路由；浏览器代理不一定接管终端 SSH 流量。
- `ssh -v roihu-gpu` 可以查看连接诊断，不要分享私钥或验证码。
- GPU 环境为 ARM 架构；旧 Puhti Python 环境和 CPU 环境不能直接复用，需要重新准备。
- 本包使用 `roihu/` 中的 Slurm 脚本及固定 PyTorch 容器。原始研究仓库的 `puhti/` 入口不属于本包。

## 官方参考

- [Roihu 入门和项目开通](https://docs.csc.fi/support/tutorials/roihu/)
- [SSH 密钥及证书](https://docs.csc.fi/supercomputing/connecting/ssh-keys/)
- [MyCSC](https://my.csc.fi)
