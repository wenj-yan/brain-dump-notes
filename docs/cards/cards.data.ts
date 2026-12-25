import { createContentLoader } from 'vitepress'
import { resolveDate } from '../.vitepress/utils/posts'

export interface BoxMeta {
  id: string
  name: string
  desc: string
  accent: string
  order: number
}

export interface CardItem {
  id: string
  title: string
  url: string
  date: string
  box: string
  tags: string[]
  html: string
  plainText: string
}

export interface CardBoxData {
  boxes: (BoxMeta & { count: number })[]
  cards: CardItem[]
}

/**
 * 卡片盒子配置：键名对应 docs/cards/<目录名>/
 * 未在此处登记的新子目录也会自动生成一个盒子，无需改动代码。
 */
const BOX_CONFIG: Record<string, Omit<BoxMeta, 'id'>> = {
  operator: {
    name: '算子与底层',
    desc: 'CUDA / CANN / TileLang 速记',
    accent: 'teal',
    order: 1,
  },
  model: {
    name: '模型与算法',
    desc: '架构细节、公式与概念卡片',
    accent: 'indigo',
    order: 2,
  },
  quant: {
    name: '量化与压缩',
    desc: '精度、校准与数值格式',
    accent: 'amber',
    order: 3,
  },
  tools: {
    name: '工具与命令',
    desc: 'Git / Shell / 调试碎片备忘',
    accent: 'coral',
    order: 4,
  },
  guide: {
    name: '卡片盒指南',
    desc: '卡片写作规范与示例',
    accent: 'sage',
    order: 99,
  },
}

const FALLBACK_ACCENTS = ['teal', 'amber', 'coral', 'indigo', 'sage']

function hashAccent(key: string): string {
  let h = 0
  for (let i = 0; i < key.length; i++) h = (h * 31 + key.charCodeAt(i)) >>> 0
  return FALLBACK_ACCENTS[h % FALLBACK_ACCENTS.length]
}

function stripLeadingH1(html: string): string {
  return html.replace(/^\s*<h1\b[^>]*>[\s\S]*?<\/h1>\s*/i, '')
}

function toPlainText(src: string): string {
  return src
    .replace(/\r/g, '')
    .replace(/^---[\s\S]*?\n---\n?/, '')
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/[#>*`_\-\[\]()]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

export default createContentLoader('cards/*/*.md', {
  includeSrc: true,
  render: true,
  transform(raw): CardBoxData {
    const cards: CardItem[] = raw
      .filter(p => !p.url.endsWith('/'))
      .map((p) => {
        const parts = p.url.split('/').filter(Boolean)
        const box = decodeURIComponent(parts[1] ?? 'inbox')
        const fm = p.frontmatter ?? {}
        const title =
          fm.title ??
          p.src?.match(/^#\s+(.+)$/m)?.[1]?.replace(/`/g, '') ??
          decodeURIComponent((parts[parts.length - 1] ?? '').replace(/\.html$/, ''))

        const tags = Array.isArray(fm.tags)
          ? fm.tags.map(String)
          : typeof fm.tags === 'string'
            ? fm.tags.split(/[,，]/).map(s => s.trim()).filter(Boolean)
            : []

        return {
          id: p.url,
          title,
          url: p.url,
          date: resolveDate(fm.date, p.url),
          box,
          tags,
          html: stripLeadingH1(p.html ?? ''),
          plainText: toPlainText(p.src ?? ''),
        }
      })
      .sort((a, b) => (a.date < b.date ? 1 : a.date > b.date ? -1 : a.title.localeCompare(b.title, 'zh-CN')))

    const counts = new Map<string, number>()
    for (const c of cards) {
      counts.set(c.box, (counts.get(c.box) ?? 0) + 1)
    }

    const boxes = Array.from(counts.entries())
      .map(([id, count]) => {
        const meta = BOX_CONFIG[id]
        return {
          id,
          name: meta?.name ?? id,
          desc: meta?.desc ?? '知识卡片分类盒',
          accent: meta?.accent ?? hashAccent(id),
          order: meta?.order ?? 50,
          count,
        }
      })
      .sort((a, b) => a.order - b.order || a.name.localeCompare(b.name, 'zh-CN'))

    return { boxes, cards }
  },
})
