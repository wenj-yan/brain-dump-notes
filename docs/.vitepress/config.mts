import { defineConfig } from 'vitepress'
import { withMermaid } from 'vitepress-plugin-mermaid'

const base = '/brain-dump-notes/'

export default withMermaid(defineConfig({
  title: 'Brain Dump Notes',
  description: '学习笔记',
  base,
  lastUpdated: true,
  markdown: { math: true },
  vite: {
    optimizeDeps: {
      include: ['mermaid', 'fastdom'],
    },
  },
  themeConfig: {
    nav: [
      { text: '首页', link: '/' },
      { text: '知识卡片', link: '/cards/' },
    ],
    sidebar: {
      '/cards/': [],
      '/': [
        {
          text: 'profiling',
          collapsed: false,
          items: [
            { text: '计算性能分析', link: '/notes/profiling/compute-performance-analysis' },
          ],
        },
        {
          text: 'paper read',
          items: [],
        },
        {
          text: 'verl-omni',
          collapsed: false,
          items: [
            {
              text: 'PR思路学习',
              collapsed: false,
              items: [
                { text: '如何为 verl-omni 增加 DGPO 算法', link: '/notes/verl-omni/PR思路学习/verl-omni-dgpo-pr-733' },
              ]
            },
          ],
        },
        {
          text: 'vllm-omni',
          collapsed: false,
          items: [
            {
              text: 'PR思路学习',
              collapsed: false,
              items: [
                { text: 'MiniMax-H3 的 MXFP8 量化与 SwiGLU 融合优化——PR#7988', link: '/notes/vllm-omni/PR思路学习/minimax-h3-mxfp8-pr-7988' },
              ]
            },
          ],
        },
        {
          text: '模型架构',
          collapsed: false,
          items: [
            { text: 'Qwen4-35B-A3B 架构解析', link: '/notes/model/qwen4' },
          ],
        },
        {
          text: '算子设计',
          collapsed: false,
          items: [
            {
              text: 'CUDA',
              collapsed: false,
              items: [
                { text: '[算子][CUDA]reduction算子优化', link: '/notes/operator/cuda/reduction' },
                { text: '[算子][CUDA]softmax算子优化', link: '/notes/operator/cuda/softmax' },
              ]
            },
            {
              text: 'CANN',
              collapsed: false,
              items: [
                { text: '[CANN]AscendC算子开发全流程记录', link: '/notes/operator/cann/AscendC' },
              ]
            },
            {
              text: 'TileLang',
              collapsed: false,
              items: [
                { text: 'Gated DeltaNet Decode 算子解析', link: '/notes/operator/tilelang/fused_recurrent_gated_delta_rule' },
                { text: '分块并行GDN算子的严格数学原理与TileLang 工程实现', link: '/notes/operator/tilelang/chunk_parallel_gdn' },
                { text: 'Qwen4 QSA 解析与融合算子设计', link: '/notes/operator/tilelang/qwen4-qsa' },
              ]
            }
          ],
        },
        {
          text: '量化',
          collapsed: false,
          items: [
            {
              text: '工具',
              collapsed: false,
              items: [
                { text: '[量化][工具]AMCT量化工具实践记录', link: '/notes/quant/tools/amct' },
              ]
            },
          ],
        },
        {
          text: '踩坑记录',
          collapsed: false,
          items: [
            {
              text: '量化',
              collapsed: false,
              items: [
                { text: '量化校准数据集怎么影响模型计算的', link: '/notes/troubleshooting/quant/multimodal-quantization-calibration' },
              ],
            },
            {
              text: 'CANN',
              collapsed: false,
              items: [
                { text: 'TileLang 与 CANN TVM 冲突问题踩坑', link: '/notes/troubleshooting/cann/tvm-conflict' },
              ],
            },
          ],
        },
      ],
    },
    search: { provider: 'local' },
    outline: { level: [2, 4], label: '本页目录' },
    editLink: {
      pattern: 'https://github.com/wenj-yan/brain-dump-notes/edit/main/docs/:path',
      text: '在 GitHub 上编辑此页',
    },
    lastUpdatedText: '最近更新',
    docFooter: { prev: '上一篇', next: '下一篇' },
    socialLinks: [
      { icon: 'github', link: 'https://github.com/wenj-yan/brain-dump-notes' },
    ],
  },
}))
