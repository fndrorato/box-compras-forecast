class Config:
    SQLSERVER_CONNECTION_STRING = (
        "DRIVER={FreeTDS};SERVER=192.168.30.8;PORT=1402;DATABASE=pegasus;"
        "UID=consulta;PWD=123consulta;TDS_Version=7.1;"
    )

    POSTGRES_CONNECTION_STRING = (
        "host=host.docker.internal dbname=boxmayorista user=boxuser password=1234"
    )
    
    LOCAL_POSTGRES_CONNECTION_STRING = (
        "host=127.0.0.1 dbname=boxmayorista user=boxuser password=1234"
    )    
