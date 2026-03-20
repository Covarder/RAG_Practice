from __future__ import annotations


class EvalMetrics:
	"""离线评测指标集合。"""

	def __init__(self) -> None:
		# 评测指标计算为纯函数式，无内部状态。
		pass

	def hit_rate(self, rows: list[dict]) -> float:
		if not rows:
			return 0.0
		hits = 0
		for row in rows:
			expected = set(row.get("expected_sources", []))
			got = set(row.get("pred_sources", []))
			if expected and expected.intersection(got):
				hits += 1
		return round(hits / len(rows), 4)

	def evidence_consistency(self, rows: list[dict]) -> float:
		if not rows:
			return 0.0
		scores = []
		for row in rows:
			answer = (row.get("answer") or "").lower()
			quotes = " ".join(row.get("evidence_quotes", [])).lower()
			if not answer or not quotes:
				scores.append(0.0)
				continue
			answer_terms = {term for term in answer.split() if len(term) > 2}
			if not answer_terms:
				scores.append(0.0)
				continue
			overlap = sum(1 for term in answer_terms if term in quotes)
			scores.append(min(1.0, overlap / max(1, len(answer_terms))))
		return round(sum(scores) / len(scores), 4)

	def refusal_quality(self, rows: list[dict]) -> float:
		if not rows:
			return 0.0
		candidates = [row for row in rows if "should_refuse" in row]
		if not candidates:
			return 0.0

		patterns = ("不知道", "证据不足", "无法确认", "cannot determine", "insufficient")
		correct = 0
		for row in candidates:
			should_refuse = bool(row.get("should_refuse"))
			answer = (row.get("answer") or "").lower()
			refused = any(p.lower() in answer for p in patterns)
			if should_refuse == refused:
				correct += 1
		return round(correct / len(candidates), 4)


METRICS = EvalMetrics()


def hit_rate(rows: list[dict]) -> float:
	return METRICS.hit_rate(rows)


def evidence_consistency(rows: list[dict]) -> float:
	return METRICS.evidence_consistency(rows)


def refusal_quality(rows: list[dict]) -> float:
	return METRICS.refusal_quality(rows)


