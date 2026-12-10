"""Launch only after health verification, using ADA's existing absolute proxy."""
import html,json,os,socket,subprocess,sys,time,urllib.request
from pathlib import Path
import psutil
from .experiment_console import atomic_json


def launch(root,port=0,app='fast',proxy_prefix=None):
    root=Path(root).resolve();record=root/('front-'+app+'.json')
    if record.exists():
        info=json.loads(record.read_text())
        try:
            process=psutil.Process(info['pid'])
            if abs(process.create_time()-info['created'])<.01 and urllib.request.urlopen(info['health'],timeout=2).status==200:
                return _display(info['url'])
        except (psutil.Error,OSError):pass
    if not port:
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    if proxy_prefix is None and os.name!='nt':
        source=json.loads((root/'config.json').read_text())['source']
        if source['kind']=='athena' or os.environ.get('JUPYTERHUB_SERVICE_PREFIX'):
            proxy_prefix=os.environ.get('JUPYTERHUB_SERVICE_PREFIX','/jupyterlab/default/').rstrip('/')+f'/proxy/absolute/{port}'
    prefix=(proxy_prefix or '').rstrip('/')
    env=dict(os.environ,MODEL_ARENA_ADA_RUN=str(root))
    args=[sys.executable,'-m','streamlit','run',str(Path(__file__).with_name('ada_'+('fast' if app=='fast' else 'progress')+'_app.py')),
          '--server.address','127.0.0.1','--server.port',str(port),'--server.headless','true','--server.runOnSave','true','--browser.gatherUsageStats','false']
    if prefix:args+=['--server.baseUrlPath',prefix.lstrip('/')]
    with (root/('front-'+app+'.log')).open('a') as output:
        process=subprocess.Popen(args,env=env,stdout=output,stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    health=f'http://127.0.0.1:{port}{prefix}/_stcore/health'
    for _ in range(100):
        if process.poll() is not None:raise RuntimeError((root/('front-'+app+'.log')).read_text()[-3000:])
        try:
            if urllib.request.urlopen(health,timeout=1).status==200:break
        except OSError:time.sleep(.25)
    else:raise TimeoutError('The monitor did not become healthy; inspect its saved log')
    url=(prefix+'/' if prefix else f'http://127.0.0.1:{port}/')
    atomic_json(record,dict(pid=process.pid,created=psutil.Process(process.pid).create_time(),health=health,url=url))
    return _display(url)


def _display(url):
    from IPython.display import HTML,display
    display(HTML(f'<a href="{html.escape(url)}" target="_blank" rel="noopener">Abrir monitor ↗</a>'))
    return url
