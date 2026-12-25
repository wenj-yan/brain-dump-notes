---
name: add-card
description: 向 brain-dump-notes 仓库的知识卡片盒（docs/cards/）添加碎片化小知识卡片。用户要求记一张卡片、添加知识卡片、收纳碎片想法或 TIL 时使用。
---

# 添加知识卡片

知识卡片用于记录短小精悍、1 屏内可读完的碎片知识（概念辨析、命令备忘、公式速记、简短踩坑结论），与 `docs/notes/` 的大笔记分离。

## 流程

1. 查看 `docs/cards/cards.data.ts` 中已有的盒子配置（`BOX_CONFIG`）以及 `docs/cards/` 下现有子目录。
2. 如果用户未明确指定放进哪个分类盒子，根据内容推荐最合适的已有盒子或提议新建盒子目录，简短确认即可（信息已明确时可直接写入，保持低摩擦）。
3. 在 `docs/cards/<盒子目录>/<简短英文或拼音slug>.md` 创建卡片文件：
   - frontmatter 包含 `title`、`date`（当天 `YYYY-MM-DD`）和 1~3 个精炼的 `tags`。
   - 正文保持凝练，无需重复写 `# 一级标题`（卡片页眉已展示 `title`；若写了也会自动去重）。
   - LaTeX 公式保留 `$...$` / `$$...$$`，独立公式前后留空行。
4. 若新建了盒子目录且需要中文名称、简介或特定配色，可在 `docs/cards/cards.data.ts` 的 `BOX_CONFIG` 中补充映射。**无需修改 `docs/.vitepress/config.mts`**。
5. 运行 `npm run docs:build` 验证构建通过，向用户汇报卡片路径与所属盒子。
