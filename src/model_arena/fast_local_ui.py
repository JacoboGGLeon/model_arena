"""Serve SQLite via the original 0.1.10 Fast UI and its repository queries."""
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3
import sys

import pandas as pd
import streamlit as st

from model_arena._mac_runtime.observatorio_athena.ui import render_app
from model_arena.presentation import publication_view


@dataclass(frozen=True)
class LocalConfig:
    dataset: str
    fingerprint: int
    initial_publication_id: str = "affine"
    display_timezone: str = "America/Mexico_City"
    storage_label: str = "SQLite"
    initial_page: str = "Historia y budgets"
    external_publication_selector: bool = False

    @staticmethod
    def table(name):
        return name


class LocalQueries:
    def __init__(self, conn, original=False, publication=None, method='MAD publicado'):
        self.conn = conn
        self.original = original
        self.publication = publication or {}
        self.method=method
        self.ewma_scope={}
        if method=='EWMA experimental':
            info=pd.read_sql_query('SELECT * FROM ewma_postprocess',conn)
            if len(info):self.ewma_scope=info.iloc[0].to_dict()
        conn.create_function("strpos",2,lambda value, needle:(value or "").find(needle)+1)
        sql = """
        CREATE TEMP VIEW publications AS
        SELECT 'affine' publication_id,'exp-gru-0110-Afín' run_id,1 shards,
               '2026-12-09T19:00:01Z' published_at,'affine' manifest_uri,
               'GRU X3 fija · Afín vs. original · TEST reservado · FX disponible en MXP' protocol
        UNION ALL
        SELECT 'post2','exp-gru-0110-Original',1,'2026-12-09T19:00:00Z','post2',
               'GRU X3 fija · Original vs. afín · TEST reservado · FX disponible en MXP';
        CREATE TEMP VIEW inventory AS
        SELECT i.*, p.run_id,p.publication_id,'0' segment,
               CASE WHEN i.cohort='Con pronóstico' THEN p.publication_id||'_0' END candidate,
               CASE WHEN i.cohort='Con pronóstico' THEN 'Configuración fija' END selection_source
        FROM main.inventory i CROSS JOIN publications p;
        CREATE TEMP VIEW history AS
        SELECT h.*,p.run_id,p.publication_id,'0' segment FROM main.history h CROSS JOIN publications p;
        CREATE TEMP VIEW daily AS
        SELECT w.*,p.run_id,p.publication_id,'0' segment,
               w.q025 model_q025,w.q50 model_q50,w.q975 model_q975,
               b.q025 baseline_q025,b.q50 baseline_q50,b.q975 baseline_q975
        FROM main.daily_raw w JOIN main.daily_raw b USING(account_id,date,target,fold)
        JOIN publications p ON w.model=p.publication_id
        WHERE b.model<>w.model AND b.model IN ('affine','post2');
        CREATE TEMP VIEW event_source AS
        SELECT e.*, p.run_id,p.publication_id,
               CASE WHEN e.source=p.publication_id THEN 'Winner'
                    WHEN e.source='Regla contable' THEN 'Regla contable' ELSE 'Baseline' END mapped_source
        FROM main.events e CROSS JOIN publications p
        WHERE e.source IN('affine','post2','Regla contable');
        CREATE TEMP VIEW engine2 AS
        SELECT e.*,p.run_id,p.publication_id,'FUTURO' segment FROM engine2_mac2 e
        JOIN publications p ON e.data_mach_learning_model_type=p.publication_id||'_0';
        CREATE TEMP VIEW engine3 AS
        SELECT e.*,p.run_id,p.publication_id,e.fold segment FROM engine3_mac2 e
        JOIN publications p ON e.comparison_model=p.publication_id;
        CREATE TEMP VIEW candidates AS
        SELECT p.run_id,p.publication_id,p.publication_id||'_0' candidate,'X3' input,
               '{"family":"encoder_decoder","encoder_kind":"gru","width":64,"lr":0.001}' parameters_json
        FROM publications p;
        CREATE TEMP VIEW hpo_trials AS
        SELECT run_id,publication_id,'X3' input,0 trial_number FROM publications WHERE 0;
        CREATE TEMP VIEW training_learning AS
        SELECT p.run_id,p.publication_id,l.model||'_'||l.candidate candidate,l.fold,l.target,l.epoch,
               'train' split,l.train loss FROM learning l JOIN publications p ON l.model=p.publication_id
        UNION ALL
        SELECT p.run_id,p.publication_id,l.model||'_'||l.candidate,l.fold,l.target,l.epoch,
               'validation',l.validation FROM learning l JOIN publications p ON l.model=p.publication_id
        WHERE l.validation IS NOT NULL;
        CREATE TEMP VIEW local_metrics AS
        SELECT m.*,i.budget,i.taxonomy,i.cohort,p.run_id,p.publication_id,
               CASE WHEN m.model=p.publication_id THEN 'Winner' ELSE 'Baseline' END role
        FROM mac2_metrics_by_account m JOIN main.inventory i USING(account_id)
        CROSS JOIN publications p WHERE m.model IN ('post2','affine')
        UNION ALL
        SELECT m.*,i.budget,i.taxonomy,i.cohort,p.run_id,p.publication_id,'Modeling'
        FROM mac2_metrics_by_account m JOIN main.inventory i USING(account_id)
        JOIN publications p ON p.publication_id=m.model;
        CREATE TEMP VIEW arena_summary AS
        SELECT *, mape*n mape_sum,mae*n ae_sum,mse*n se_sum,smape*n smape_sum,
               0 covered_sum,0 width_sum,mae*n ae_scaled_sum,mse*n se_scaled_sum
        FROM (
        SELECT run_id,publication_id,role,model candidate,'paired' comparison_id,'X3' input,
               budget,taxonomy,cohort,currency,target,fold,count(DISTINCT account_id) accounts,
               sum(n) n,sum(mape_n) mape_n,sum(mae*n)/sum(n) mae,sum(mse*n)/sum(n) mse,
               sum(smape*smape_n)/sum(smape_n) smape,sum(mape*mape_n)/sum(mape_n) mape
        FROM local_metrics GROUP BY run_id,publication_id,role,candidate,budget,taxonomy,cohort,currency,target,fold
        UNION ALL
        SELECT run_id,publication_id,role,model,'paired','X3',budget,taxonomy,cohort,currency,target,'ALL',
               count(DISTINCT account_id),sum(n),sum(mape_n),sum(mae*n)/sum(n),sum(mse*n)/sum(n),
               sum(smape*smape_n)/sum(smape_n),sum(mape*mape_n)/sum(mape_n)
        FROM local_metrics WHERE fold IN('F1','F2','F3')
        GROUP BY run_id,publication_id,role,model,budget,taxonomy,cohort,currency,target);
        """
        if original:
            start = sql.index('CREATE TEMP VIEW publications AS')
            end = sql.index('CREATE TEMP VIEW inventory AS')
            sql = sql[:start] + """CREATE TEMP VIEW publications AS
            SELECT 'original50' publication_id,'0.1.10-original-50' run_id,1 shards,
                   '2026-12-09T20:46:00Z' published_at,'original50' manifest_uri,
                   'Original 0.1.10 · perfil 03 completo · 50 series · F1–F3 y FUTURO · FX disponible en MXP' protocol;
            """ + sql[end:]
            sql = sql.replace("p.publication_id||'_0' END candidate", "(SELECT w.candidate FROM original_winners w WHERE w.account_id=i.account_id AND w.target='saldo') END candidate")
            sql = sql.replace("'Configuración fija'", "'Selección original por serie/budget'")
            sql = sql.replace("b.model IN ('affine','post2')", "b.model='persistencia'")
            sql = sql.replace("e.source IN('affine','post2','Regla contable')", "e.source IN('original50','persistencia','Regla contable')")
            sql = sql.replace("e.data_mach_learning_model_type=p.publication_id||'_0'", "e.data_mach_learning_model_type LIKE p.publication_id||'_%'")
            start = sql.index('CREATE TEMP VIEW candidates AS')
            end = sql.index('CREATE TEMP VIEW hpo_trials AS')
            sql = sql[:start] + 'CREATE TEMP VIEW candidates AS SELECT p.run_id,p.publication_id,c.* FROM original_candidates c CROSS JOIN publications p;\n' + sql[end:]
            sql = sql.replace("l.model||'_'||l.candidate", "l.candidate")
            sql = sql.replace("m.model IN ('post2','affine')", "m.model IN ('original50','persistencia')")
        if publication:
            from model_arena._mac_runtime.observatorio_athena.common import literal
            sql=sql.replace("'0.1.10-original-50'",literal(publication['name']))
            sql=sql.replace("'Original 0.1.10 · perfil 03 completo · 50 series · F1–F3 y FUTURO · FX disponible en MXP'",literal(publication['protocol']))
            if 'configuración fija' in publication['protocol'].lower() or 'ajuste final' in publication['protocol'].lower():
                sql=sql.replace("'Selección original por serie/budget'","'Configuración fija'")
            elif 'HPO' in publication['protocol']:
                sql=sql.replace("'Selección original por serie/budget'","'HPO global por modelo/objetivo'")
        if method=='EWMA experimental':
            sql=sql.replace('main.daily_raw','main.daily_ewma_raw').replace('main.history h','main.history_ewma h').replace('main.events e','main.events_ewma e')
            if self.ewma_scope.get('mac_rules'):sql=sql.replace('FROM engine3_mac2 e','FROM engine3_ewma_mac2 e')
            if conn.execute("SELECT count(*) FROM sqlite_master WHERE name='engine2_ewma_mac2'").fetchone()[0]:
                sql=sql.replace('FROM engine2_mac2 e','FROM engine2_ewma_mac2 e')
        conn.executescript(sql)
        from model_arena._mac_runtime.observatorio_athena.schemas import SCHEMAS
        columns = ",".join("mapped_source AS source" if c=="source" else c for c in SCHEMAS["events"].names)
        conn.execute(f"CREATE TEMP VIEW events AS SELECT {columns},run_id,publication_id FROM event_source")

    def publication_manifest(self, uri):
        view = publication_view(["saldo","variacion"],[],labels={"saldo":"Saldo","variacion":"Variación"},
                                metrics=["SMAPE","MAE","RMSE"],routing=["account_id","target"])
        folds = self.publication.get('folds') or (["F1","F2","F3","FUTURO"] if self.original else ["F1","F2","F3","TEST","FUTURO"])
        reference='percentiles' if self.method=='Percentiles publicados' else 'mad'
        history={}
        if self.publication.get('base_band_method')=='Percentiles':
            history={'history_views':['EWMA causal','Percentiles','Superposición'],
                     'history_default':'EWMA causal' if self.method=='EWMA experimental' else 'Percentiles'}
        return {"view":view | history | {"interval_method":reference,'mac2_events':True,"display_folds":folds,'alert_method':self.method,'persisted_alert_methods':True,'ewma_scope':self.ewma_scope},
                "interval":{"method":reference,"window":20,"multiplier":2}}

    def all(self, sql):
        frame = pd.read_sql_query(re.sub(r"\bDATE\s+(?=')","",sql),self.conn)
        for name in ("has_alert","overdraft"):
            if name in frame:
                frame[name] = frame[name].fillna(0).astype(bool)
        return frame, {}

    def execute(self, sql):
        return {"sql":sql,"bytes_scanned":0}

    def page(self, handle, token):
        page = int(token or 0)
        frame, _ = self.all(handle["sql"]+f" LIMIT 26 OFFSET {25*page}")
        return frame.iloc[:25], str(page+1) if len(frame)>25 else None
