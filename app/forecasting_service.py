import pandas as pd
import numpy as np
import psycopg2
import warnings
from datetime import datetime, timedelta
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import osno 
import sys

warnings.filterwarnings('ignore')

# Variáveis Globais de Status (ATUALIZADAS DURANTE O PROCESSAMENTO)
# O progresso total é distribuído assim: 5% (load), 85% (loop), 10% (save)
FORECAST_STATUS = {'progress': 0, 'total': 0, 'completed': 0, 'error': None, 'data': None}
FORECAST_TASK_RUNNING = False

# Variável de versão para rastrear qual script criou o forecast
MODEL_VERSION = "20251009_V1"

# Tentar importar Prophet
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

# Tentar importar XGBoost
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


# =============================================================================
# 1. FUNÇÕES DE ACESSO AO BANCO DE DADOS (Inalteradas)
# ...
# =============================================================================

def load_data(pg_conn_str):
    """Carrega os dados de vendas e calendário do PostgreSQL."""
    conn = psycopg2.connect(pg_conn_str)
    
    # Sua query de load_data
    sales = pd.read_sql("""
        SELECT s.date, s.store_id, s.item_id, i.nivel3 as category, i.brand, 
        SUM(s.quantity) AS quantity, 
        ROUND(SUM(s.quantity * s.price) / NULLIF(SUM(s.quantity), 0), 0) AS unit_price
        FROM public.sales_sale AS s
        JOIN public.items_item AS i ON s.item_id = i.code::int
        WHERE i.section = 'BEBIDAS'
          AND i.is_disabled_purchase = false
        GROUP BY s.date, s.store_id, s.item_id, i.nivel3, i.brand
        ORDER BY s.date, s.store_id, s.item_id
    """, conn)
    
    calendar = pd.read_sql("SELECT date, is_holiday, holiday_name FROM public.sales_calendar", conn)
    conn.close()
    
    sales['date'] = pd.to_datetime(sales['date'])
    calendar['date'] = pd.to_datetime(calendar['date'])
    data = sales.merge(calendar, on='date', how='left')
    data['is_holiday'] = data['is_holiday'].fillna(False)
    
    return data

def save_forecasts_to_db(df, pg_conn_str):
    """Salva ou atualiza as previsões dos modelos no PostgreSQL.
    
    Inclui correções de rollback e conversão de tipos para estabilidade.
    """
    if df.empty:
        print("DataFrame de previsões está vazio. Nada para salvar.")
        return
    
    conn = psycopg2.connect(pg_conn_str)
    cur = conn.cursor()
    
    # Lista de TODAS as colunas que o SQL espera
    required_columns = [
        'store_id', 'item_id', 'forecast_date',
        'prophet_prediction', 'arima_prediction', 'holt_winters_prediction', 
        'xgboost_prediction', 'linear_regression_prediction', 'random_forest_prediction',     
        'best_model', 'best_prediction',
        'model_rmse', 'model_mape', 'model_mae',
        'brand', 'category',
        'model_version'
    ]
    
    # 1. Garante que todas as colunas existam no DF com valor None, se ausentes
    for col in required_columns:
        if col not in df.columns:
            df[col] = None 

    # Define a versão do modelo para todos os registros
    df['model_version'] = MODEL_VERSION
            
    # 2. Itera sobre o DataFrame como uma lista de dicionários
    for row_dict in df.to_dict('records'):
        
        try:
            # 3. CONSTRUÇÃO SEGURA DA TUPLA DE DADOS (16 ELEMENTOS)
            data_tuple = (
                # IDs
                row_dict.get('store_id'), 
                row_dict.get('item_id'), 
                row_dict.get('forecast_date'),
                
                # Previsões (6 modelos)
                row_dict.get('prophet_prediction'), 
                row_dict.get('arima_prediction'), 
                row_dict.get('holt_winters_prediction'), 
                row_dict.get('xgboost_prediction'),
                row_dict.get('linear_regression_prediction'), 
                row_dict.get('random_forest_prediction'), 
                
                # Best Model & Predictions
                row_dict.get('best_model'), 
                row_dict.get('best_prediction'),
                
                # 💡 CORREÇÃO CRÍTICA: CONVERTER MÉTRICAS PARA STRING
                str(row_dict.get('model_rmse')), 
                str(row_dict.get('model_mape')), 
                str(row_dict.get('model_mae')), 
                
                # Characteristics
                row_dict.get('brand'), 
                row_dict.get('category'),
                
                row_dict.get('model_version')
            )
            
            # (DEBUG PRINT REMOVIDO PARA EVITAR POLUIÇÃO NO LOG, mas mantido se precisar)
            
            # 4. EXECUÇÃO SQL
            cur.execute("""
                INSERT INTO sales_salesforecast (
                    store_id, item_id, forecast_date,
                    prophet_prediction, arima_prediction, holt_winters_prediction, 
                    xgboost_prediction, linear_regression_prediction, random_forest_prediction,     
                    best_model, best_prediction,
                    model_rmse, model_mape, model_mae,
                    brand, category,
                    model_version,
                    is_active,
                    created_at, updated_at
                )
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s, %s, %s, True, NOW(),NOW()) 
                ON CONFLICT (store_id, item_id, forecast_date)
                DO UPDATE SET
                    prophet_prediction = EXCLUDED.prophet_prediction,
                    arima_prediction = EXCLUDED.arima_prediction,
                    holt_winters_prediction = EXCLUDED.holt_winters_prediction,
                    xgboost_prediction = EXCLUDED.xgboost_prediction,
                    linear_regression_prediction = EXCLUDED.linear_regression_prediction, 
                    random_forest_prediction = EXCLUDED.random_forest_prediction,       
                    best_model = EXCLUDED.best_model,
                    best_prediction = EXCLUDED.best_prediction,
                    model_rmse = EXCLUDED.model_rmse,
                    model_mape = EXCLUDED.model_mape,
                    model_mae = EXCLUDED.model_mae,
                    brand = EXCLUDED.brand,
                    category = EXCLUDED.category,
                    model_version = EXCLUDED.model_version,
                    is_active = EXCLUDED.is_active,
                    updated_at = NOW();
            """, data_tuple) 
            
        except Exception as e:
            # 💡 AÇÃO CRÍTICA: ROLLBACK para limpar o estado de transação abortada no PostgreSQL
            conn.rollback() 
            
            # Imprime o erro completo (agora deve mostrar o erro real do DB)
            print("=" * 60)
            print(f"❌ ERRO GRAVE EM REGISTRO INDIVIDUAL: {e}")
            print(f"❌ O item problemático é: Item {row_dict.get('item_id')}, Loja {row_dict.get('store_id')}")
            print(f"❌ DADOS COMPLETOS DO REGISTRO: {row_dict}")
            print("=" * 60)
            # Continua para o próximo item
            continue
    
    # 5. COMMIT final
    conn.commit()
    cur.close()
    conn.close()


# =============================================================================
# 2. FUNÇÕES DE PREPARAÇÃO E CLASSIFICAÇÃO DOS DADOS
# ... (create_time_features, classify_products, etc. - Mantenha todas aqui)
# =============================================================================

def create_time_features(df):
    """Cria features temporais que podem ser usadas pelos modelos (e.g., XGBoost)."""
    df = df.copy()
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['day'] = df['date'].dt.day
    df['dayofweek'] = df['date'].dt.dayofweek
    df['week'] = df['date'].dt.isocalendar().week.astype(int)
    df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    return df

def classify_products(df):
    """Classifica produtos por sazonalidade e faixa de preço."""
    price_stats = df.groupby('item_id')['unit_price'].agg(['mean', 'median']).reset_index()
    p33 = price_stats['median'].quantile(0.33)
    p66 = price_stats['median'].quantile(0.66)
    
    def price_category(price):
        if price <= p33: return 'BARATO'
        elif price <= p66: return 'MEDIO'
        else: return 'CARO'
    
    price_stats['price_category'] = price_stats['median'].apply(price_category)
    df = df.merge(price_stats[['item_id', 'price_category']], on='item_id', how='left')
    
    monthly_sales = df.groupby(['item_id', 'month'])['quantity'].sum().reset_index()
    monthly_cv = monthly_sales.groupby('item_id')['quantity'].agg(lambda x: x.std() / x.mean() if x.mean() > 0 else 0).reset_index()
    monthly_cv.columns = ['item_id', 'seasonality_cv']
    
    def seasonality_category(cv):
        if cv < 0.3: return 'ESTAVEL'
        elif cv < 0.8: return 'SAZONAL'
        else: return 'INTERMITENTE'
    
    monthly_cv['seasonality_category'] = monthly_cv['seasonality_cv'].apply(seasonality_category)
    df = df.merge(monthly_cv[['item_id', 'seasonality_category']], on='item_id', how='left')
    
    return df

def calculate_metrics(y_true, y_pred):
    """Calcula RMSE, MAPE e MAE."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    mape = mape if not np.isnan(mape) and np.isfinite(mape) else 0.0
    mae = mean_absolute_error(y_true, y_pred) 
    return {'RMSE': rmse, 'MAPE': mape, 'MAE': mae} 

# =============================================================================
# 3. SISTEMA INTELIGENTE DE SELEÇÃO DE MODELOS
# ... (Manter ModelSelector e ForecastingModels aqui)
# =============================================================================

class ModelSelector:
    """Sistema inteligente para seleção de modelos baseado nas características dos produtos"""
    # ... (métodos internos)
    def __init__(self):
        self.model_rules = self._define_model_rules()
        
    def _define_model_rules(self):
        return {
            'ESTAVEL_BARATO': ['Holt-Winters', 'ARIMA', 'XGBoost'],
            'ESTAVEL_MEDIO': ['Prophet', 'Holt-Winters', 'XGBoost'],
            'ESTAVEL_CARO': ['Prophet', 'ARIMA', 'XGBoost'],
            
            'SAZONAL_BARATO': ['Prophet', 'Holt-Winters', 'XGBoost'],
            'SAZONAL_MEDIO': ['Prophet', 'Holt-Winters', 'ARIMA'],
            'SAZONAL_CARO': ['Prophet', 'ARIMA', 'XGBoost'],
            
            'INTERMITENTE_BARATO': ['XGBoost', 'Prophet'],
            'INTERMITENTE_MEDIO': ['XGBoost', 'Prophet'],
            'INTERMITENTE_CARO': ['Prophet', 'XGBoost']
        }
        
    def get_recommended_models(self, seasonality_category, price_category):
        key = f"{seasonality_category}_{price_category}"
        return self.model_rules.get(key, ['Prophet', 'ARIMA', 'Holt-Winters', 'XGBoost'])

class ForecastingModels:
    """Classe para gerenciar múltiplos modelos de forecasting"""
    # ... (métodos internos: prepare_data_for_item, analyze_time_series_characteristics, select_best_models_for_item, prophet_model, arima_model, holt_winters_model, xgboost_model)
    
    def __init__(self):
        self.model_selector = ModelSelector()
        
    def prepare_data_for_item(self, df, item_id, store_id=None):
        """Prepara dados de quantidade para um item específico, garantindo série completa."""
        if store_id:
            item_data = df[(df['item_id'] == item_id) & (df['store_id'] == store_id)].copy()
        else:
            item_data = df[df['item_id'] == item_id].groupby('date').agg({
                'quantity': 'sum', 'is_holiday': 'max', 'dayofweek': 'first', 'month': 'first'
            }).reset_index()
        
        date_range = pd.date_range(start=item_data['date'].min(), end=item_data['date'].max(), freq='D')
        full_dates = pd.DataFrame({'date': date_range})
        item_data = full_dates.merge(item_data, on='date', how='left')
        item_data['quantity'] = item_data['quantity'].fillna(0)
        item_data = create_time_features(item_data)
        
        return item_data.set_index('date')
        
    def analyze_time_series_characteristics(self, ts):
        """Analisa características da série temporal para melhor seleção de modelo"""
        characteristics = {}
        x = np.arange(len(ts))
        slope, _, r_value, _, _ = stats.linregress(x, ts.values)
        characteristics['trend_strength'] = abs(r_value)
        weekly_autocorr = ts.autocorr(lag=7)
        characteristics['weekly_seasonality'] = abs(weekly_autocorr) if not pd.isna(weekly_autocorr) else 0
        try:
            adf_result = adfuller(ts.dropna())
            characteristics['is_stationary'] = adf_result[1] < 0.05
        except:
            characteristics['is_stationary'] = False
        zero_ratio = (ts == 0).sum() / len(ts)
        characteristics['is_intermittent'] = zero_ratio > 0.3
        return characteristics
    
    def select_best_models_for_item(self, ts, item_characteristics):
        """Seleciona os melhores modelos para um item baseado em suas características"""
        ts_characteristics = self.analyze_time_series_characteristics(ts)
        recommended_models = self.model_selector.get_recommended_models(
            item_characteristics.get('seasonality_category', 'ESTAVEL'),
            item_characteristics.get('price_category', 'MEDIO')
        )
        if ts_characteristics.get('is_intermittent', False):
            recommended_models = ['XGBoost', 'Prophet'] + [m for m in recommended_models if m not in ['XGBoost', 'Prophet']]
        if ts_characteristics.get('weekly_seasonality', 0) > 0.5 and 'Prophet' not in recommended_models[:2]:
            recommended_models = ['Prophet'] + [m for m in recommended_models if m != 'Prophet']
        return recommended_models[:3]
        
    
    def prophet_model(self, ts, periods=28):
        """Modelo Prophet"""
        if not PROPHET_AVAILABLE: return None, None
        df_prophet = ts.reset_index()[['date', 'quantity']]
        df_prophet.columns = ['ds', 'y']
        try:
            model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False, changepoint_prior_scale=0.05)
            model.fit(df_prophet)
            future = model.make_future_dataframe(periods=periods)
            forecast = model.predict(future)
            return model, forecast[['ds', 'yhat']].tail(periods).set_index('ds')['yhat']
        except Exception:
            return None, None

    def arima_model(self, ts, periods=28):
        """Modelo Auto ARIMA (simplified)"""
        try:
            from statsmodels.tsa.arima.model import ARIMA
        except ImportError:
            return None, None
            
        best_aic = np.inf
        best_order = (1,1,1)
        for p in range(3):
            for d in range(2):
                for q in range(3):
                    try:
                        model = ARIMA(ts.values, order=(p,d,q))
                        fitted_model = model.fit(disp=False)
                        if fitted_model.aic < best_aic:
                            best_aic = fitted_model.aic
                            best_order = (p,d,q)
                    except:
                        continue
        
        try:
            model = ARIMA(ts.values, order=best_order)
            fitted_model = model.fit(disp=False)
            forecast = fitted_model.forecast(steps=periods)
            return fitted_model, pd.Series(forecast, index=pd.date_range(start=ts.index[-1] + timedelta(days=1), periods=periods))
        except:
            return None, None

    def holt_winters_model(self, ts, periods=28):
        """Modelo Holt-Winters (Exponential Smoothing)"""
        seasonal_periods = 7 if len(ts) >= 2 * 7 else None
        
        try:
            if seasonal_periods:
                model = ExponentialSmoothing(ts, trend='add', seasonal='add', seasonal_periods=seasonal_periods)
            else:
                model = ExponentialSmoothing(ts, trend='add', seasonal=None)
            
            fitted_model = model.fit()
            forecast = fitted_model.forecast(periods)
            
            return fitted_model, forecast
        except Exception:
            return None, None
    
    def xgboost_model(self, ts, periods=28):
        """Modelo XGBoost para Time Series"""
        if not XGBOOST_AVAILABLE: return None, None
            
        df = ts.reset_index()
        df.columns = ['date', 'quantity']
        df['lag_1'] = df['quantity'].shift(1)
        df['lag_7'] = df['quantity'].shift(7)
        df['lag_14'] = df['quantity'].shift(14)
        df['rolling_mean_7'] = df['quantity'].rolling(7).mean()
        df = create_time_features(df)
        
        df = df.dropna()
        
        if len(df) < 30: return None, None
        
        feature_cols = ['lag_1', 'lag_7', 'lag_14', 'rolling_mean_7', 'dayofweek', 'month', 'day', 'is_weekend']
        X_train = df[feature_cols]
        y_train = df['quantity']
        
        model = xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, objective='reg:squarederror')
        model.fit(X_train, y_train)
        
        last_date = ts.index[-1]
        future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=periods)
        forecasts = []
        current_data = ts.tail(15).reset_index()
        current_data.columns = ['date', 'quantity']
        
        for i in range(periods):
            row_date = future_dates[i]
            X_pred = {
                'dayofweek': row_date.dayofweek,
                'month': row_date.month,
                'day': row_date.day,
                'is_weekend': int(row_date.dayofweek in [5, 6])
            }
            
            # Recalculando features sequencialmente
            history_for_lags = np.concatenate([current_data['quantity'].values, np.array(forecasts)])
            
            X_pred['lag_1'] = history_for_lags[-1]
            X_pred['lag_7'] = history_for_lags[-7] if len(history_for_lags) >= 7 else X_pred['lag_1']
            X_pred['lag_14'] = history_for_lags[-14] if len(history_for_lags) >= 14 else X_pred['lag_1']
            
            X_pred['rolling_mean_7'] = np.mean(history_for_lags[-7:]) if len(history_for_lags) >= 7 else current_data['quantity'].mean()
            
            X_pred_df = pd.DataFrame([X_pred])[feature_cols]
            pred = model.predict(X_pred_df)[0]
            pred = max(0, pred)
            forecasts.append(pred)
        
        return model, pd.Series(forecasts, index=future_dates)

def process_item_forecast(df_item, item_group, forecast_periods=60):
    """Processa o forecasting para um item (ou item/loja) específico, 
    com lógica para ignorar ou adaptar para séries curtas.
    """
    item_id, store_id = item_group
    item_char = df_item.iloc[0][['category', 'brand', 'price_category', 'seasonality_category']].to_dict()
    
    fm = ForecastingModels()
    ts = fm.prepare_data_for_item(df_item, item_id, store_id=store_id)['quantity']
    ts_full = ts.copy()
    ts_len = len(ts_full.dropna())

    # 1. VERIFICAÇÃO MÍNIMA DE DADOS
    # Requisito mínimo de dados para modelos de TS (ex: 60 dias)
    if ts_len < 60:
        print(f"Item {item_id}, Loja {store_id} - Ignorado (apenas {ts_len} pontos).")
        return None

    # 2. DEFINIÇÃO DE BACKTESTING
    # Para fazer backtesting (calcular RMSE/MAPE), precisamos de pelo menos 2x o período de forecast.
    # Ex: 60 dias para treino + 60 dias para teste = 120 dias
    MIN_DATA_FOR_BACKTEST = 2 * forecast_periods 
    do_backtest = ts_len >= MIN_DATA_FOR_BACKTEST
    
    # 3. DIVISÃO DA SÉRIE
    if do_backtest:
        # Se há dados suficientes (>= 120 dias), usamos a divisão padrão
        ts_train_val = ts[ts.index.min() : ts.index[-forecast_periods]]
        ts_train = ts_train_val[:-forecast_periods]
        ts_test = ts_train_val[-forecast_periods:]
    else:
        # Se não há dados suficientes, treinamos em TUDO e pulamos o cálculo de métricas.
        # ts_train será usado para calcular as métricas (com zero)
        ts_train = ts_full 
        ts_test = pd.Series([]) # Série vazia para garantir que o código não falhe na próxima etapa
    
    # if len(ts_train_val.dropna()) < 60: return None # Linha removida/substituída pela lógica acima
    
    recommended_models = fm.select_best_models_for_item(ts_train, item_char)
    results = {}
    
    model_map = {
        'Prophet': fm.prophet_model, 'ARIMA': fm.arima_model, 
        'Holt-Winters': fm.holt_winters_model, 'XGBoost': fm.xgboost_model
    }
    
    for model_name in recommended_models:
        if model_name in model_map:
            
            # --- Treinamento e Avaliação (Backtest Condicional) ---
            if do_backtest:
                # Treinar e prever no período de teste para avaliação (usando ts_train)
                _, forecast_test_series = model_map[model_name](ts_train, periods=forecast_periods)
                
                if forecast_test_series is not None and len(forecast_test_series) == forecast_periods:
                    metrics = calculate_metrics(ts_test.values, forecast_test_series.values)
                else:
                    metrics = {'RMSE': 999999.0, 'MAPE': 999999.0} # Penaliza modelos que falham no backtest
            else:
                # Sem backtesting, métricas são zeradas (indicando falta de avaliação)
                metrics = {'RMSE': 0.0, 'MAPE': 0.0} 
            
            # --- Previsão Final (Sempre usa ts_full) ---
            # Previsão final: Treinar em TODOS os dados disponíveis (ts_full) e prever o futuro
            _, final_forecast = model_map[model_name](ts_full, periods=forecast_periods)
            
            if final_forecast is not None:
                results[model_name] = {
                    'metrics': metrics,
                    'prediction': final_forecast.values.tolist(),
                    'forecast_dates': final_forecast.index.strftime('%Y-%m-%d').tolist()
                }
                
    if not results: return None
        
    # Lógica de seleção do melhor modelo
    # Se não houve backtesting (MAPE/RMSE = 0), o primeiro modelo da lista recomendada é o "melhor"
    if do_backtest:
        best_model = min(results, key=lambda m: results[m]['metrics']['RMSE'])
    else:
        best_model = recommended_models[0]
        
    best_prediction = results[best_model]['prediction']
    
    # 🚀 NOVO: Função para garantir que a previsão seja não negativa e inteira
    def clean_prediction(pred_list):
        # Arredonda e garante que o valor seja >= 0
        return [max(0, round(p)) if p is not None else None for p in pred_list]    

    # Aplica a limpeza nas previsões
    clean_best_prediction = clean_prediction(best_prediction)

    prophet_pred_clean = clean_prediction(results.get('Prophet', {}).get('prediction', [None] * forecast_periods))
    arima_pred_clean = clean_prediction(results.get('ARIMA', {}).get('prediction', [None] * forecast_periods))
    holt_winters_pred_clean = clean_prediction(results.get('Holt-Winters', {}).get('prediction', [None] * forecast_periods))
    xgboost_pred_clean = clean_prediction(results.get('XGBoost', {}).get('prediction', [None] * forecast_periods))
    
    output_df = pd.DataFrame({
        'store_id': store_id, 'item_id': item_id,
        'forecast_date': [datetime.strptime(d, '%Y-%m-%d').date() for d in results[best_model]['forecast_dates']],
        'best_model': best_model, 
        'best_prediction': clean_best_prediction, # <--- USANDO A PREVISÃO LIMPA
        'model_rmse': results[best_model]['metrics']['RMSE'], 
        'model_mape': results[best_model]['metrics']['MAPE'],
        'model_mae': results[best_model]['metrics']['MAE'],
        'brand': item_char['brand'], 'category': item_char['category'],
        
        # Previsões geradas (usando as listas limpas)
        'prophet_prediction': prophet_pred_clean,
        'arima_prediction': arima_pred_clean,
        'holt_winters_prediction': holt_winters_pred_clean,
        'xgboost_prediction': xgboost_pred_clean,
        
        # GARANTIR QUE AS COLUNAS AUSENTES EXISTAM COM VALOR NONE
        'linear_regression_prediction': clean_prediction(results.get('Linear-Regression', {}).get('prediction', [None] * forecast_periods)),
        'random_forest_prediction': clean_prediction(results.get('Random-Forest', {}).get('prediction', [None] * forecast_periods)),
    })
    
    return output_df


# =============================================================================
# 4. FUNÇÃO PRINCIPAL EXECUTÁVEL PELO FLASK (AGORA COM PROGRESSO REAL)
# =============================================================================

def main_forecast_pipeline(pg_conn_str, forecast_periods=60):
    """
    Executa o pipeline principal, atualizando o status de progresso global.
    """
    global FORECAST_STATUS # Permite modificar o dicionário global
    
    if not PROPHET_AVAILABLE or not XGBOOST_AVAILABLE:
        FORECAST_STATUS['error'] = "Modelos Prophet/XGBoost ausentes."
        return pd.DataFrame(), pd.DataFrame()

    print("\n[Service] Iniciando Pipeline de Forecasting...")
    
    # 1. Carregamento, Criação de Features e Classificação
    try:
        data = load_data(pg_conn_str)
        # CORREÇÃO DO ERRO ANTERIOR: Criar features temporais antes de classificar
        data = create_time_features(data) 
        data = classify_products(data)
    except Exception as e:
        import traceback
        print(f"❌ Erro na carga/preparação dos dados: {e}")
        traceback.print_exc()
        FORECAST_STATUS['error'] = f"Erro na carga/preparação dos dados: {e}"
        return pd.DataFrame(), pd.DataFrame()
    
    # 2. Identificação de Itens
    unique_items = data[['item_id', 'store_id']].drop_duplicates().values
    total_items = len(unique_items)
    
    # Atualiza o status global com a contagem total (85% do processo)
    FORECAST_STATUS['total'] = total_items
    FORECAST_STATUS['completed'] = 0
    
    all_forecasts = []
    
    # 3. Processamento Iterativo
    for i, (item_id, store_id) in enumerate(unique_items):
        print(f"[{i+1}/{total_items}] Processando Item: {item_id}, Loja: {store_id}")
        
        df_item = data[(data['item_id'] == item_id) & (data['store_id'] == store_id)]
        
        try:
            forecast_df = process_item_forecast(df_item, (item_id, store_id), forecast_periods)
            if forecast_df is not None:
                all_forecasts.append(forecast_df)
            
        except Exception as e:
            print(f"❌ Erro ao processar item {item_id} na loja {store_id}: {e}")
            
        # 🚀 ATUALIZAÇÃO DE PROGRESSO DINÂMICO AQUI
        FORECAST_STATUS['completed'] = i + 1
        
        if total_items > 0:
            # 5% (Load) + 85% * (Itens Concluídos / Total)
            progress_pct = 5 + int(85 * (FORECAST_STATUS['completed'] / total_items))
            FORECAST_STATUS['progress'] = min(90, progress_pct) # Garante que não ultrapasse 90%
            
    if not all_forecasts:
        empty_df = pd.DataFrame()
        return empty_df, empty_df
        
    final_df = pd.concat(all_forecasts, ignore_index=True)
    
    # Retorna o DataFrame duas vezes (result e summary)
    return final_df, final_df
