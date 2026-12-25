---
title: git worktree 并行切分支速查（示例）
date: 2026-12-25
tags: [Git, 效率]
---

不想反复 `git stash` 或克隆多份大仓库时，用 `worktree` 共享同一份 `.git` 历史并行开发：

```bash
# 为已有或新建分支挂出独立工作目录
git worktree add ../repo-feat-x -b feat/x

# 查看与清理已删除的 worktree
git worktree list
git worktree remove ../repo-feat-x
```

> 同一个分支不能同时在两个 worktree 中检出。
