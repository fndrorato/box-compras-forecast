from flask import current_app as app, render_template, request, jsonify
from .transfer import transfer_bi_sucursales, transfer_bi_proveedores, transfer_bi_productos
from .transfer import progress_state, start_transfer_productos_thread
from .transfer import start_transfer_orders_thread, start_transfer_stock_thread
from .transfer import start_transfer_sales_thread
from .forecasting_service import (
    main_forecast_pipeline, 
    save_forecasts_to_db,
    FORECAST_STATUS,
    FORECAST_TASK_RUNNING
)
from threading import Thread
import time
from .config import Config

transfer_tasks = {
    'bi_sucursales': {
        'button_label': 'Transferir Sucursais',
    },
    'bi_proveedores': {
        'button_label': 'Transferir Fornecedores',
    },  
}

task_running = {'bi_productos': False}

@app.route('/', methods=['GET', 'POST'])
def home():
    message = None

    if request.method == 'POST':
        task = request.form.get('task')

        if task == 'bi_sucursales':
            message = transfer_bi_sucursales(Config.SQLSERVER_CONNECTION_STRING, Config.POSTGRES_CONNECTION_STRING)

        elif task == 'bi_proveedores':
            message = transfer_bi_proveedores(Config.SQLSERVER_CONNECTION_STRING, Config.POSTGRES_CONNECTION_STRING)

        elif task == 'bi_productos':
            # NÃO executar pesado aqui. Apenas sinalizar que a execução foi iniciada no background.
            if task_running.get('bi_productos'):
                message = "Transferência de Produtos já está em andamento."
            else:
                # Apenas mensagem informativa; quem dispara o processamento real é /start_transfer
                message = "Transferência de Produtos iniciada em background."

    return render_template('transfer.html', transfer_tasks=transfer_tasks, message=message)

@app.route('/start_transfer', methods=['POST'])
def start_transfer():
    print("Recebida requisição para iniciar transferência de produtos.")  # log no terminal

    if not task_running.get('bi_productos'):
        print("Iniciando thread de transferência de produtos.")
        task_running['bi_productos'] = True
        progress_state['percent'] = 0
        start_transfer_productos_thread(Config.SQLSERVER_CONNECTION_STRING, Config.POSTGRES_CONNECTION_STRING)
        return jsonify({"status": "started", "message": "Transferência iniciada em background"})
    else:
        return jsonify({"status": "already_running", "message": "Já existe uma transferência em andamento"})

@app.route('/progress', methods=['GET'])
def progress():
    return jsonify({
        "progress": progress_state.get("percent", 0),
        "error": progress_state.get("error")
    })

@app.route('/progress_orders', methods=['GET'])
def progress_orders():
    state = progress_state.get("orders", {"percent": 0, "error": None})
    return jsonify({"progress": state.get("percent", 0), "error": state.get("error")})

@app.route('/start_transfer_orders', methods=['POST'])
def start_transfer_orders():
    print("Recebida requisição para transferir ordens de compra.")
    if not task_running.get('orders'):
        print("Iniciando thread de transferência de ordens.")
        task_running['orders'] = True
        progress_state['orders'] = {"percent": 0, "error": None}
        start_transfer_orders_thread(Config.SQLSERVER_CONNECTION_STRING, Config.POSTGRES_CONNECTION_STRING)
        return jsonify({"status": "started", "message": "Transferência de ordens iniciada em background"})
    else:
        return jsonify({"status": "already_running", "message": "Já existe uma transferência de ordens em andamento"})
  
@app.route('/start_transfer_stock', methods=['POST'])
def start_transfer_stock():
    if not task_running.get('stock'):
        print("Iniciando thread de transferência de estoque.")
        task_running['stock'] = True
        progress_state['stock'] = {"percent": 0, "error": None}
        start_transfer_stock_thread(Config.SQLSERVER_CONNECTION_STRING, Config.POSTGRES_CONNECTION_STRING)
        return jsonify({"status": "started"})
    else:
        return jsonify({"status": "already_running"})

@app.route('/progress_stock', methods=['GET'])
def progress_stock():
    state = progress_state.get("stock", {"percent": 0, "error": None})
    return jsonify({"progress": state.get("percent", 0), "error": state.get("error")})


@app.route('/start_transfer_sales', methods=['POST'])
def start_transfer_sales():
    if not task_running.get('sales'):
        print("Iniciando thread de transferência de vendas.")
        task_running['sales'] = True
        progress_state['sales'] = {"percent": 0, "error": None}
        start_transfer_sales_thread(Config.SQLSERVER_CONNECTION_STRING, Config.POSTGRES_CONNECTION_STRING)
        return jsonify({"status": "started"})
    else:
        return jsonify({"status": "already_running"})

@app.route('/progress_sales', methods=['GET'])
def progress_sales():
    state = progress_state.get("sales", {"percent": 0, "error": None})
    return jsonify({"progress": state.get("percent", 0), "error": state.get("error")})

def run_forecast_task_in_background():
    """Função wrapper para rodar o pipeline na thread e atualizar o status."""
    global FORECAST_TASK_RUNNING
    
    # 1. Limpar e iniciar status (0%)
    FORECAST_STATUS.update({'progress': 0, 'total': 0, 'completed': 0, 'error': None, 'data': None})
    FORECAST_TASK_RUNNING = True

    try:
        # main_forecast_pipeline atualiza o progresso de 5% a 90%
        results, summary = main_forecast_pipeline(Config.POSTGRES_CONNECTION_STRING)
        
        # O pipeline terminou (progresso ~90%)
        
        if summary is not None and not summary.empty:
            # 🚀 Ponto de atualização de progresso: Início da Gravação no DB
            FORECAST_STATUS['progress'] = 95 
            
            save_forecasts_to_db(summary, Config.POSTGRES_CONNECTION_STRING)
            
            # 🚀 Fim: 100%
            FORECAST_STATUS['data'] = summary.to_dict('records')
            FORECAST_STATUS['progress'] = 100
            message = f"Previsão concluída com sucesso! {len(summary)} registros salvos."
        else:
            message = "Previsão concluída, mas nenhum dado gerado."

        FORECAST_STATUS['total'] = len(summary) if summary is not None else 0
        
    except Exception as e:
        FORECAST_STATUS['error'] = str(e)
        FORECAST_STATUS['progress'] = -1 # Indica erro
        message = f"Erro fatal durante a previsão: {e}"
        
    finally:
        FORECAST_TASK_RUNNING = False
        print(message) # Logar o resultado final

@app.route("/forecast", methods=["GET"])
def forecast_page():
    """Renderiza a página principal de forecast (GET)"""
    return render_template("forecast.html", message=None, status=FORECAST_STATUS)

@app.route("/start_forecast", methods=["POST"])
def start_forecast():
    """Rota para iniciar a tarefa de forecasting em background."""
    global FORECAST_TASK_RUNNING
    
    if FORECAST_TASK_RUNNING:
        return jsonify({'status': 'running', 'message': 'Tarefa já em execução.'}), 200

    # Inicia a thread de execução
    thread = Thread(target=run_forecast_task_in_background)
    thread.start()
    
    return jsonify({'status': 'started', 'message': 'Pipeline iniciado em segundo plano.'}), 202

@app.route("/forecast_progress", methods=["GET"])
def forecast_progress():
    """Rota para o JavaScript fazer o polling e verificar o status e %."""
    
    # Se a tarefa parou e temos dados, retornamos 100% e os dados
    if not FORECAST_TASK_RUNNING and FORECAST_STATUS['data'] is not None:
        return jsonify({
            'progress': 100,
            'status': 'completed',
            'data': FORECAST_STATUS['data'] 
        })
    
    # Se houver erro, retornamos a mensagem
    if FORECAST_STATUS['error']:
         return jsonify({'progress': -1, 'status': 'error', 'error': FORECAST_STATUS['error']})

    # Caso contrário, retornamos o progresso atual
    return jsonify({
        'progress': FORECAST_STATUS['progress'],
        'status': 'running'
    })

# Nota: A rota original de POST /forecast deve ser removida ou renomeada para evitar conflito.
# A lógica de execução foi movida para /start_forecast.
# A rota /forecast agora é apenas GET para carregar o template.
