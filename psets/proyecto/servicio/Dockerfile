# La imagen del servicio de prediccion de fallas de SSD. Se construye desde
# psets/proyecto/ (necesita modelado/ ademas de servicio/), despues de exportar
# el modelo con python -m servicio.exportar_modelo:
#
#     docker build -f servicio/Dockerfile -t servicio-fallas-ssd .
#     docker run -p 8000:8000 servicio-fallas-ssd
#
# El modelo, su version y su umbral viajan dentro de la imagen: el contenedor
# no necesita llegar al servidor de MLflow.
FROM python:3.11-slim
WORKDIR /app
COPY servicio/requirements.txt servicio/requirements.txt
RUN pip install --no-cache-dir -r servicio/requirements.txt
COPY modelado/pipeline_proyecto.py modelado/pipeline_proyecto.py
COPY servicio/api.py servicio/deriva.py servicio/modelo.joblib servicio/modelo_info.json servicio/referencia_deriva.json servicio/
ENV RUTA_REGISTRO=/app/monitoreo/predicciones.jsonl
EXPOSE 8000
CMD ["uvicorn", "servicio.api:app", "--host", "0.0.0.0", "--port", "8000"]
