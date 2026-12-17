import { createContentLoader } from 'vitepress'
import { byDateDesc, toPost } from './.vitepress/utils/posts'

const topics: Record<string, string> = {
  model: '模型架构',
  operator: '算子设计',
  profiling: '性能分析',
  quant: '量化',
  troubleshooting: '踩坑记录',
}

export default createContentLoader('notes/**/*.md', {
  includeSrc: true,
  transform(raw) {
    return raw
      .filter(p => !p.url.endsWith('/'))
      .map(p => {
        const folder = decodeURIComponent(p.url.split('/')[2])
        return { ...toPost(p), section: topics[folder] ?? folder }
      })
      .sort(byDateDesc)
  },
})
