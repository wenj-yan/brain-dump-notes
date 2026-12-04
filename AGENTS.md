# 仓库工作说明

在本仓库新建或导入笔记前，先读取并遵循 `.agents/skills/add-note/SKILL.md`，完成写入前的信息确认。

## 笔记公式

本站的 VitePress 配置未启用 LaTeX 数学渲染。新建或导入笔记时，将 `$...$`、`$$...$$` 等 LaTeX 公式转换为可直接显示的 Markdown 文本。运算符使用 `×`、`−`、`∑` 等 Unicode 字符，上下标使用 `<sup>` 和 `<sub>`，例如 `S<sub>t</sub>` 和 `K<sup>T</sup>`。独立公式前后各留一个空行，并在构建后的页面中检查显示效果。
