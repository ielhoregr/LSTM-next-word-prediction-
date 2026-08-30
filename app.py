
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model 
import numpy as np 
import json
import pickle
import streamlit as st 


@st.cache_resource
def load_assets():
   # load model 
    model = load_model('lstm.keras')

    # load tokenizer 
    with open('tokenizer.pkl','rb') as file:
        tokenizer = pickle.load(file) 

    # load config parameters from training 
    with open('config.json', 'r') as file:
        config = json.load(file)

    return model, tokenizer, config 

try:
    model, tokenizer, config = load_assets() 
    seq_len = config["seq_len"]
except Exception as e:
    st.error(f"Error loading model assets: {e}")
    st.stop() 





def predict_next_word(model, tokenizer, text, seq_len, temperature=0.8):
    tokenized = tokenizer.texts_to_sequences([text])
    input_seq = np.array(pad_sequences(tokenized, maxlen=seq_len, padding='pre'))
    prob = model.predict(input_seq, verbose=0)[0]

    # temperature scaling: lower = closer to greedy, higher = more random
    prob = np.log(prob + 1e-8) / temperature
    prob = np.exp(prob) / np.sum(np.exp(prob))

    pred = np.random.choice(len(prob), p=prob)
    return tokenizer.index_word.get(pred, "")


def generate_text(model, tokenizer, seed_text, seq_len, num_words=10, temperature=0.8):
    text = seed_text
    for _ in range(num_words):
        next_word = predict_next_word(model, tokenizer, text, seq_len, temperature)
        if next_word and next_word.lower() != "<oov>":
            text += " " + next_word
    return text

# Streamllit UI 

st.title("Next-Word & Text Generation App")
st.write("Generate text using a pre-trained LSTM sequence model.")

#slidebar control 
st.sidebar.header("Generation Parameters")
num_words = st.sidebar.slider("Words to Generate", min_value=1, max_value=100, value=15, step=1)
temperature = st.sidebar.slider(
    "Temperature (Randomness)", 
    min_value=0.1, 
    max_value=1.5, 
    value=0.8, 
    step=0.05,
    help="Lower values make output more deterministic; higher values increase randomness."
)

#User Input
seed_text = st.text_input("Enter your seed text:", placeholder="Once upon a time...")

# Generation Trigger
if st.button("Generate Text", type="primary"):
    if not seed_text.strip():
        st.warning("Please enter some seed text to start generation.")
    else:
        with st.spinner("Generating text..."):
            output_text = generate_text(
                model=model,
                tokenizer=tokenizer,
                seed_text=seed_text,
                seq_len=seq_len,
                num_words=num_words,
                temperature=temperature,
            )
        
        st.subheader("Generated Output:")
        st.write(output_text)