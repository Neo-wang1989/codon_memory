# 发布手册

## 前置条件

1. 代码已推到 GitHub 仓库（本目录尚未初始化 git / 无 remote）；
2. 仓库配置好 PyPI token（Settings → Secrets and variables → Actions →
   New repository secret，名称 `PYPI_TOKEN`，值来自 PyPI API token）；
3. 本机已装 `build` 与 `twine`（`pip install -e ".[dev]"`）。

## 一键发布流程

```bash
# 1) 版本号（pyproject.toml 与 codon_memory/__init__.py 保持一致）
# 2) 本地构建并校验
python -m build
python -m twine check dist/*

# 3) 初始化 git（首次）并提交
git init
git add .
git commit -m "codon-memory v0.2.0"

# 4) 关联远程仓库（首次）
git remote add origin https://github.com/<你的账号>/codon-memory.git
git branch -M main

# 5) 打 tag 并推送（触发 .github/workflows/publish.yml）
git tag v0.2.0
git push -u origin main
git push origin v0.2.0
```

推送后 GitHub Actions 自动：构建 sdist+wheel → 安装验证 → 上传 PyPI。

## 验证

```bash
pip install codon-memory
codon-memory --version      # 应输出 0.2.0
codon-memory doctor
```

## 迭代发布（后续版本）

```bash
# 更新版本号后
python -m build
git add . && git commit -m "codon-memory vX.Y.Z"
git tag vX.Y.Z && git push origin vX.Y.Z
```
