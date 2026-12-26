"""La voz de Alphard en Qwen3.5-4B heretic con LoRA. La línea de comandos está en lora_qwen35.py.

  data.py    conversaciones a tokens: el <pensamiento>, la plantilla y la máscara de la loss
  model.py   cargar Qwen3.5, ponerle la LoRA y calcular la loss sin armar todos los logits
  train.py   el ciclo de entrenamiento, que se reanuda solo
  export.py  la LoRA (o el modelo entero) a GGUF para llama.cpp
"""
