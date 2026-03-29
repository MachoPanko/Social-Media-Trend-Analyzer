"""Association rule mining over enrichments — Block 11.

Each post becomes a "transaction" containing items: entity names +
escalation_direction + content_type + urgency.  FP-Growth discovers
frequent itemsets and association rules (support, confidence, lift).

Pure computation over Stage A outputs, $0 cost.
"""

from __future__ import annotations

import pandas as pd
import structlog
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

from social_listen.models import PostEnrichment

logger = structlog.get_logger()

# Minimum support: fraction of posts containing the itemset.
_MIN_SUPPORT = 0.03
# Minimum confidence for a rule to be reported.
_MIN_CONFIDENCE = 0.5
# Minimum lift — rules below 1.0 are negatively correlated and uninteresting.
_MIN_LIFT = 1.2


def mine_association_rules(
    enrichments: dict[str, PostEnrichment],
    min_support: float = _MIN_SUPPORT,
    min_confidence: float = _MIN_CONFIDENCE,
    min_lift: float = _MIN_LIFT,
) -> pd.DataFrame:
    """Run FP-Growth + association rules on enrichment transactions.

    Parameters
    ----------
    enrichments : dict[str, PostEnrichment]
        URI-keyed enrichments from Block 6.
    min_support, min_confidence, min_lift : float
        Filtering thresholds for rules.

    Returns
    -------
    pd.DataFrame
        Association rules with columns: antecedents, consequents,
        support, confidence, lift — sorted by lift descending.
        Empty DataFrame if no rules meet the thresholds.
    """
    transactions: list[list[str]] = []

    for enr in enrichments.values():
        items: list[str] = []
        # Entity names as items
        items.extend(f"entity:{e.name}" for e in enr.entities)
        # Classification tags as items
        if enr.classification:
            items.append(f"escalation:{enr.classification.escalation_direction.value}")
            items.append(f"content:{enr.classification.content_type.value}")
            items.append(f"urgency:{enr.classification.urgency.value}")

        if items:
            transactions.append(items)

    _min_transactions = 5
    if len(transactions) < _min_transactions:
        logger.warning("too_few_transactions_for_rules", count=len(transactions))
        return pd.DataFrame()

    # Encode to one-hot matrix
    te = TransactionEncoder()
    te_array = te.fit(transactions).transform(transactions)
    df = pd.DataFrame(te_array, columns=te.columns_)  # ty: ignore[invalid-argument-type]

    # FP-Growth for frequent itemsets
    freq = fpgrowth(df, min_support=min_support, use_colnames=True)
    if freq.empty:
        logger.info("no_frequent_itemsets", min_support=min_support)
        return pd.DataFrame()

    # Generate association rules
    rules = association_rules(freq, metric="confidence", min_threshold=min_confidence)
    if rules.empty:
        logger.info("no_rules_above_threshold", min_confidence=min_confidence)
        return pd.DataFrame()

    # Filter by lift and sort
    rules = rules[rules["lift"] >= min_lift].sort_values("lift", ascending=False).reset_index(drop=True)

    logger.info(
        "association_rules_mined",
        transactions=len(transactions),
        frequent_itemsets=len(freq),
        rules_found=len(rules),
    )
    return rules
