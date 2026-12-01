# Column assignment for the preprocessing notebook.
# TEMPLATE: copy to col_config.py and fill in (that file is git-ignored).
COLUMNS = {
    "target": "TARGET_COL",
    "id_cols": [],    # kept aside (returned as ids_score), never used as features
    "numeric": [],    # continuous / count variables
    "nominal": [],    # unordered categories (auto high-card if > threshold levels)
    "high_card": [],    # force-treat these nominal columns as high-cardinality
    "ordinal": {},    # {"col": ["lowest", "middle", "highest"]}  (order matters)
    "datetime": [],    # date columns -> year, month, weekday, is_weekend
    "drop": [],    # columns to remove explicitly
    # numeric columns checked by hand: they look like codes (few whole-number values, a code-like
    # name, 99 / -1) but really are numbers, or ordinal codes already in the right order.
    # Without this the column-type checks stop the run.
    "numeric_confirmed": [],
    # XAI (Phase 3-4): variables a home owner can actually change (e.g. by a renovation).
    # Counterfactuals (DiCE) may only vary these. Also listed in one of the lists above.
    "actionable": [],
}
# Every column of the training file must be in one list above (or be the target).
