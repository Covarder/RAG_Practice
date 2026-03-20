from __future__ import annotations


class QueryRouter:
    """智能查询路由：按复杂度/关系密集度/推理需求选择检索阶段。"""

    def __init__(self, rules: dict[str, list[str]] | None = None) -> None:
        self.rules = rules or {
            "complexity": ["原理", "机制", "流程", "pipeline", "步骤", "分析", "how", "why"],
            "relation_dense": [
                "关系",
                "影响",
                "依赖",
                "关联",
                "因果",
                "compare",
                "vs",
                "对比",
                "比较",
                "区别",
            ],
            "reasoning_need": [
                "推理",
                "证明",
                "trade-off",
                "权衡",
                "挑战",
                "瓶颈",
                "limitation",
                "ablation",
            ],
        }
        self._hint_aliases = {
            "general": "simple",
            "result": "simple",
            "definition": "medium",
            "comparison": "complex",
            "challenge": "complex",
        }

    def _normalize_hint(self, route_hint: str | None) -> str | None:
        if not route_hint:
            return None
        hint = route_hint.strip().lower()
        if hint in {"simple", "medium", "complex"}:
            return hint
        return self._hint_aliases.get(hint)

    def _analyze_query_features(self, query: str) -> dict[str, int]:
        q = (query or "").lower()
        tokens = [t for t in q.replace("?", " ").replace("？", " ").split() if t]
        complexity_score = int(len(tokens) >= 12) + int(any(k in q for k in self.rules["complexity"]))
        relation_score = int(any(k in q for k in self.rules["relation_dense"]))
        reasoning_score = int(any(k in q for k in self.rules["reasoning_need"]))
        return {
            "complexity": complexity_score,
            "relation_density": relation_score,
            "reasoning_need": reasoning_score,
        }

    def route_query(self, query: str, route_hint: str | None = None) -> tuple[str, dict]:
        normalized_hint = self._normalize_hint(route_hint)
        if normalized_hint:
            return normalized_hint, {"by": "hint", "hint": normalized_hint}

        features = self._analyze_query_features(query)
        total_score = features["complexity"] + features["relation_density"] + features["reasoning_need"]

        if features["reasoning_need"] >= 1 or features["relation_density"] >= 1 or total_score >= 3:
            route = "complex"
        elif total_score >= 1:
            route = "medium"
        else:
            route = "simple"

        return route, {
            "by": "feature_analysis",
            "complexity": features["complexity"],
            "relation_density": features["relation_density"],
            "reasoning_need": features["reasoning_need"],
            "total_score": total_score,
        }


ROUTER = QueryRouter()


def route_query(query: str, route_hint: str | None = None) -> tuple[str, dict]:
    return ROUTER.route_query(query=query, route_hint=route_hint)


