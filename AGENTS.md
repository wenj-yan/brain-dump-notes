# 仓库工作说明

- 在本仓库新建或导入大笔记（`docs/notes/`）前，先读取并遵循 `.agents/skills/add-note/SKILL.md`，完成写入前的信息确认。
- 添加碎片化知识卡片（`docs/cards/`）时，遵循 `.agents/skills/add-card/SKILL.md`。

## 笔记公式

本站的 VitePress 配置已通过 `markdown-it-mathjax3` 启用 LaTeX 数学渲染（`markdown: { math: true }`）。新建或导入笔记时，直接保留 `$...$`、`$$...$$` 等 LaTeX 公式即可。独立公式前后各留一个空行，并在构建后的页面中检查显示效果。
