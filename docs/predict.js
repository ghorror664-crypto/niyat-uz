// Use the same trigram boundaries and rejection rules as model.py.
function predict(text, model) {
  const entries = Object.entries(model)
  const words = text.toLowerCase().replace(/[‘’ʻʼ\x60]/g, "'").match(/[a-z']+/g) || []
  const known = []
  for (const word of words) {
    const padded = '^' + word + '$'
    for (let i = 0; i < word.length; i++) {
      const feature = padded.slice(i, i + 3)
      if (entries.some(([,m]) => Object.hasOwn(m.counts, feature))) known.push(feature)
    }
  }
  const scores = entries.map(([label,m]) => {
    const score = m.prior + known.reduce((sum,k) =>
      sum + Math.log(((m.counts[k] || 0) + 1) / m.total), 0)
    return {label,score}
  }).sort((a,b) => b.score - a.score)
  const matches = [...new Set(known)]
  const margin = scores[0].score - scores[1].score
  const label = matches.length >= 3 && margin >= 1 ? scores[0].label : 'review'
  return {label, matches, margin}
}
if (typeof module !== 'undefined') module.exports = predict
