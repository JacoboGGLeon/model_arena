"""Budget finalists and chronological series assignment using seen evidence."""
import polars as pl

from .scoring import best_candidate


def assignments(scores, inventory, candidates, prior_folds, *, policy=None):
    if "component" in scores.columns:
        parts = []
        for component in sorted(scores["component"].unique()):
            subset = scores.filter(pl.col("component") == component).drop("component")
            selected = assignments(subset, inventory, candidates, prior_folds, policy=policy)
            parts.append(selected.with_columns(pl.lit(component).alias("component")))
        return pl.concat(parts)
    if candidates and getattr(candidates[0], 'target', None):
        parts=[]
        for target in dict.fromkeys(c.target for c in candidates):
            pool=[c for c in candidates if c.target==target]
            if not pool:
                raise ValueError('Missing candidates for '+target)
            # Recursive legacy selector on exactly one objective, preserving fallback policy.
            from types import SimpleNamespace
            plain=[SimpleNamespace(**{k:v for k,v in vars(c).items() if k!='target'}) for c in pool]
            part=assignments(scores.filter(pl.col('target')==target),inventory,plain,prior_folds,policy=policy)
            parts.append(part.with_columns(pl.lit(target).alias('target')))
        return pl.concat(parts)
    eligible = scores.filter(pl.col('fold').is_in(prior_folds))
    if eligible.is_empty():
        return inventory.with_columns(pl.lit(candidates[0].id).alias('candidate'),pl.lit('INITIAL_CONFIG').alias('selection_source'))
    dimensions = ['family','input'] if 'family' in eligible.columns and eligible['family'].n_unique()>1 else ['input']
    comparative = eligible.with_columns((pl.col('score')/pl.col('scale')).alias('score')) if 'rmse' in eligible.columns else eligible
    finalists = (comparative.group_by('budget',*dimensions,'candidate').agg(pl.col('score').mean())
        .sort('budget',*dimensions,'score','candidate').unique(['budget',*dimensions],keep='first'))
    global_finalists = (comparative.group_by(*dimensions,'candidate').agg(pl.col('score').mean())
        .sort(*dimensions,'score','candidate').unique(dimensions,keep='first'))
    result = []
    for row in inventory.to_dicts():
        ids = finalists.filter(pl.col('budget')==row['budget'])['candidate'].to_list()
        if not ids:
            ids=global_finalists['candidate'].to_list()
        pool=comparative.filter(pl.col('candidate').is_in(ids))
        own=(eligible if {'mae','rmse'} <= set(eligible.columns) else pool).filter(pl.col('account_id')==row['account_id']) if row['cohort']=='seen' else pl.DataFrame()
        if own.height:
            segment, source = own, 'SERIE'
        else:
            criteria = {
                'currency_budget': ((pl.col('currency') == row['currency']) & (pl.col('budget') == row['budget']), 'DIVISA_BUDGET'),
                'budget': (pl.col('budget') == row['budget'], 'BUDGET'),
                'global': (pl.lit(True), 'GLOBAL'),
            }
            for key in (policy or {}).get('fallback', ['currency_budget', 'budget', 'global']):
                predicate, source = criteria[key]
                segment = pool.filter(predicate)
                if not segment.is_empty():
                    break
        rank = segment.group_by('candidate').agg(pl.col('score').mean())
        choice = best_candidate(rank.iter_rows(named=True), score='score')['candidate']
        result.append(dict(**row,candidate=choice,selection_source=source))
    return pl.DataFrame(result)
