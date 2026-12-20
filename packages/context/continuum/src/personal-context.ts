/** Find previously stated needs and resources without changing the lexical score or relevance threshold. */
import { evidenceMatches, evidenceTerms, searchSubject } from './evidence-recall.ts'
import type { MemoryRecord } from './records.ts'
import { memorySearchTerms } from './memory-index.ts'

// These are local associations, not classification labels or proof of relevance. They may nominate
// an existing constraint for judgement, never generate an answer or grant access to another source.
const associations = [
  /\b(?:batter(?:y|ies)|charg(?:e|ers?|ing)|recharg\w*|power banks?|power supply|power adapters?)\b|电池|续航|充电|移动电源/iu,
  /\b(?:cinema|movies?|films?|shows?|series|streaming|documentar(?:y|ies)|comed(?:y|ies|ian)|sitcoms?|drama)\b|电影|影视|剧集|纪录片|喜剧|综艺/iu,
  /\b(?:accommodation|lodging|hotels?|resorts?|hostels?|guesthouses?|inns?)\b|住宿|酒店|旅馆|民宿/iu,
  /\b(?:baking|bake|desserts?|pastry|cookies?|cakes?|biscuits?|sugar|flour|dough)\b|烘焙|甜品|蛋糕|饼干|面粉|砂糖/iu,
  /\b(?:beverages?|drinks?|cocktails?|bartending|mixology|mocktails?)\b|饮品|饮料|调酒|鸡尾酒/iu,
  /\b(?:furniture|furnishing|bedrooms?|wardrobes?|dressers?|shelves|desks?|cabinets?|sofas?)\b|家具|卧室|衣柜|书架|桌子|沙发/iu,
  /\b(?:workouts?|exercis\w*|gym|fitness|training|running|jogging|cycling|swimming)\b|运动|训练|健身|跑步|游泳/iu,
  /\b(?:photography|cameras?|lenses|tripods?|flashguns?)\b|摄影|相机|镜头|三脚架/iu,
]
const filler = /^(?:any|some|like|something|need|looking|tips?|advice|recommend\w*|suggest\w*|thinking|lately|having|tonight|one|other)$/iu
const experience = /\b(?:i|we)(?:['’]ve| have)? (?:already |recently |been )*(?:tried|made|bought|own|use|using|attended|experiment\w*)\b/iu
const preference = /\b(?:i|we) (?:also |really )?(?:like|love|prefer|avoid|hate|dislike)\b|\b(?:my|our) favou?rite\b|偏好|喜欢|不爱|避免/iu
const constraint = /\b(?:as an? (?:aspiring )?|my (?:new|own|current) |i(?:['’]m| am) (?:planning|considering)|allergic to)\b/iu
const personalNeed = /我(?:的|有|想|打算|计划|用)|过敏/u

/** Build a local topic matcher once per recommendation. Only callers with an authorized user source may use it.
 * @param query - Current question, including any date header.
 * @returns A cue for the source excerpt and a check for hits on conversational wording alone.
 */
export function personalContext(query: string) {
  const body = searchSubject(query)
  const words = evidenceTerms(body)
  const terms = new Set(words.filter(word => word.length >= 3 && !filler.test(word)))
  const topics = associations.filter(topic => topic.test(body))
  const genericOnly = (record: MemoryRecord) => {
    if (!topics.length || topics.some(topic => topic.test(record.content))) return false
    const hits = evidenceMatches(record, words)
    return hits.length > 0 && hits.every(word => filler.test(word))
  }
  const match = (record: MemoryRecord) => {
    const text = searchSubject(record.content)
    const direct = memorySearchTerms(text).filter(word => terms.has(word))
    const related = topics.map(topic => topic.exec(record.content)).find(match => match !== null)
    if (!direct.length && !related) return undefined
    const intent = Number(experience.test(text)) + Number(preference.test(text)) + Number(constraint.test(text) || personalNeed.test(text))
    if (!intent) return undefined
    // Match offsets refer to the unmodified record, including any date header and multiword phrases.
    const span = related ? { start: related.index, end: related.index + related[0].length } : undefined
    return { priority: intent + Math.min(direct.length, 2), span, anchor: direct[0] }
  }
  return { match, genericOnly }
}
