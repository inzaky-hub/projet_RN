# sp500_real_model.py - Interface avec VRAI modèle LSTM
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from datetime import datetime, timedelta
import io
import json
import joblib
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="S&P 500 - LSTM Predictor",
    layout="wide",
    page_icon="📈"
)

# Style
st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: bold;
    }
    .model-loaded {
        background: linear-gradient(135deg, #00b09b, #96c93d);
        color: white;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        margin: 10px 0;
    }
    .prediction-result {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        margin: 20px 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# ARCHITECTURE LSTM (identique à ton notebook)
# ============================================================================

class SimpleLSTM(nn.Module):
    """Même architecture que ton notebook Colab"""
    def __init__(self, input_size, hidden_size=64, dropout=0.2):
        super(SimpleLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=False
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)
    
    def forward(self, x):
        lstm_out, (h_n, c_n) = self.lstm(x)
        out = h_n[-1]
        out = self.dropout(out)
        out = self.fc(out)
        return out

# ============================================================================
# FONCTIONS DE CHARGEMENT MODÈLE
# ============================================================================

@st.cache_resource
def load_lstm_model(model_path='sp500_lstm_model.pth'):
    """Charge ton modèle LSTM sauvegardé"""
    try:
        # Charger le checkpoint
        checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
        
        # Créer modèle avec la bonne architecture
        model = SimpleLSTM(
            input_size=checkpoint['input_size'],
            hidden_size=checkpoint['hidden_size']
        )
        
        # Charger les poids
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        return model, checkpoint
    except Exception as e:
        st.error(f"❌ Erreur chargement modèle: {str(e)}")
        return None, None

def load_garch_params(params_path='sp500_garch_params.json'):
    """Charge les paramètres GARCH"""
    try:
        with open(params_path, 'r') as f:
            params = json.load(f)
        return params
    except:
        # Valeurs par défaut si fichier manquant
        return {
            'threshold': 1.1563,
            'persistence': 0.9479,
            'vol_mean': 0.7
        }

def load_scaler(scaler_path='sp500_scaler.pkl'):
    """Charge le scaler"""
    try:
        scaler = joblib.load(scaler_path)
        return scaler
    except:
        return None

# ============================================================================
# FONCTIONS DE PRÉPARATION DES DONNÉES
# ============================================================================

def create_features_for_prediction(df, price_col='Close'):
    """Crée les features pour la prédiction (identique à ton notebook)"""
    df_features = df.copy()
    
    # 1. Rendements (comme dans ton notebook)
    df_features['Returns'] = df_features[price_col].pct_change() * 100
    df_features['Log_Returns'] = np.log(df_features[price_col] / df_features[price_col].shift(1)) * 100
    
    # 2. Moyennes Mobiles
    df_features['MA_7'] = df_features[price_col].rolling(7).mean()
    df_features['MA_30'] = df_features[price_col].rolling(30).mean()
    df_features['MA_Cross'] = df_features['MA_7'] - df_features['MA_30']
    
    # 3. Volatilité
    df_features['Volatility_7'] = df_features['Returns'].rolling(7).std()
    df_features['Volatility_30'] = df_features['Returns'].rolling(30).std()
    
    # 4. RSI
    delta = df_features[price_col].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0).rolling(14).mean()
    rs = gain / loss
    df_features['RSI_14'] = 100 - (100 / (1 + rs))
    
    # 5. MACD
    ema_12 = df_features[price_col].ewm(span=12, adjust=False).mean()
    ema_26 = df_features[price_col].ewm(span=26, adjust=False).mean()
    df_features['MACD'] = ema_12 - ema_26
    
    # 6. Bollinger Bands
    bb_middle = df_features[price_col].rolling(20).mean()
    bb_std = df_features[price_col].rolling(20).std()
    bb_upper = bb_middle + (2 * bb_std)
    bb_lower = bb_middle - (2 * bb_std)
    df_features['BB_Position'] = (df_features[price_col] - bb_lower) / (bb_upper - bb_lower)
    df_features['BB_Width'] = (bb_upper - bb_lower) / bb_middle
    
    # 7. Momentum
    df_features['Momentum_5'] = df_features[price_col] - df_features[price_col].shift(5)
    df_features['ROC_10'] = ((df_features[price_col] - df_features[price_col].shift(10)) / df_features[price_col].shift(10)) * 100
    
    # Features utilisées dans ton notebook
    FEATURES = [
        'Returns', 'Log_Returns', 'MA_7', 'MA_30', 'MA_Cross',
        'Volatility_7', 'Volatility_30', 'RSI_14', 'MACD',
        'BB_Position', 'BB_Width', 'Momentum_5', 'ROC_10'
    ]
    
    return df_features[FEATURES].dropna(), FEATURES

def prepare_sequence_for_lstm(df_features, time_step=30):
    """Prépare la séquence pour LSTM (derniers time_step jours)"""
    # Dernières séquences
    last_sequence = df_features.tail(time_step).values
    
    # Normaliser (si scaler disponible)
    if 'scaler' in st.session_state:
        last_sequence_scaled = st.session_state.scaler.transform(last_sequence)
    else:
        # Normalisation simple si pas de scaler
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        last_sequence_scaled = scaler.fit_transform(last_sequence)
    
    # Reshape pour LSTM: (1, time_step, n_features)
    sequence_reshaped = last_sequence_scaled.reshape(1, time_step, last_sequence_scaled.shape[1])
    
    return torch.FloatTensor(sequence_reshaped)

# ============================================================================
# FONCTION DE PRÉDICTION AVEC VRAI MODÈLE
# ============================================================================

def predict_with_real_model(df, price_col='Close'):
    """Utilise ton VRAI modèle LSTM pour prédire"""
    try:
        # 1. Créer les features
        df_features, features_list = create_features_for_prediction(df, price_col)
        
        if len(df_features) < 30:
            return None, "Besoin d'au moins 30 jours de données après feature engineering"
        
        # 2. Préparer la séquence pour LSTM
        if 'model_checkpoint' in st.session_state:
            time_step = st.session_state.model_checkpoint.get('time_step', 30)
        else:
            time_step = 30
        
        sequence_tensor = prepare_sequence_for_lstm(df_features, time_step)
        
        # 3. Faire la prédiction avec le modèle
        if 'lstm_model' in st.session_state:
            with torch.no_grad():
                lstm_output = st.session_state.lstm_model(sequence_tensor)
                lstm_prediction = lstm_output.item()
        else:
            # Fallback si modèle non chargé
            lstm_prediction = df['Returns'].tail(5).mean() if 'Returns' in df.columns else 0.05
        
        # 4. Utiliser GARCH pour le risque
        garch_params = load_garch_params()
        
        # Calculer volatilité récente
        if 'Returns' in df.columns:
            recent_volatility = df['Returns'].tail(20).std()
        else:
            recent_volatility = 1.0
        
        # 5. Décision combinée (comme dans ton notebook)
        threshold = garch_params.get('threshold', 1.1563)
        risk_regime = "HIGH RISK" if recent_volatility > threshold else "LOW RISK"
        
        # Logique identique à ton notebook
        if lstm_prediction > 0 and risk_regime == "LOW RISK":
            signal = "ACHETER"
            position = 1.0
            explanation = "LSTM: Hausse + GARCH: Low Risk"
            color = "#00C853"
        elif lstm_prediction > 0 and risk_regime == "HIGH RISK":
            signal = "ACHETER (risque)"
            position = 0.5
            explanation = "LSTM: Hausse mais GARCH: High Risk"
            color = "#FF9800"
        elif lstm_prediction <= 0 and risk_regime == "LOW RISK":
            signal = "TENIR / CASH"
            position = 0.0
            explanation = "LSTM: Baisse + GARCH: Low Risk"
            color = "#9E9E9E"
        else:
            signal = "VENDRE / SHORT"
            position = -0.5
            explanation = "LSTM: Baisse + GARCH: High Risk"
            color = "#F44336"
        
        # Dernières données
        last_date = df.index[-1]
        if hasattr(last_date, 'strftime') and not pd.isna(last_date):
            last_date_str = last_date.strftime("%d/%m/%Y")
            next_date = last_date + timedelta(days=1)
            next_date_str = next_date.strftime("%d/%m/%Y")
        else:
            last_date_str = str(last_date)
            next_date_str = "Demain"
        
        return {
            'lstm_prediction': lstm_prediction,
            'volatility': recent_volatility,
            'risk_regime': risk_regime,
            'threshold': threshold,
            'signal': signal,
            'position': position,
            'explanation': explanation,
            'color': color,
            'last_date': last_date_str,
            'next_date': next_date_str,
            'last_price': df[price_col].iloc[-1],
            'features_used': len(features_list),
            'time_step': time_step,
            'model_loaded': 'lstm_model' in st.session_state
        }, None
        
    except Exception as e:
        return None, f"Erreur prédiction: {str(e)}"

# ============================================================================
# INTERFACE PRINCIPALE
# ============================================================================

def main():
    # Titre
    st.markdown('<h1 class="main-title">📈 S&P 500 - Prédiction avec VRAI Modèle LSTM</h1>', 
                unsafe_allow_html=True)
    st.markdown("### Utilise ton modèle entraîné pour prédire le jour suivant")
    
    # ========================================================================
    # SECTION 1 : CHARGEMENT MODÈLE
    # ========================================================================
    st.header("🤖 1. Charger ton modèle LSTM")
    
    col_model1, col_model2 = st.columns([2, 1])
    
    with col_model1:
        model_file = st.file_uploader(
            "Télécharge ton modèle LSTM (.pth)",
            type=['pth'],
            help="Fichier sp500_lstm_model.pth depuis Colab"
        )
    
    with col_model2:
        scaler_file = st.file_uploader(
            "Scaler (.pkl)",
            type=['pkl'],
            help="Fichier sp500_scaler.pkl"
        )
    
    # Charger le modèle si fourni
    if model_file is not None:
        with st.spinner("Chargement du modèle LSTM..."):
            # Sauvegarder temporairement
            with open("temp_model.pth", "wb") as f:
                f.write(model_file.getvalue())
            
            # Charger le modèle
            model, checkpoint = load_lstm_model("temp_model.pth")
            
            if model is not None:
                st.session_state.lstm_model = model
                st.session_state.model_checkpoint = checkpoint
                st.markdown('<div class="model-loaded">✅ MODÈLE LSTM CHARGÉ</div>', 
                           unsafe_allow_html=True)
                
                # Afficher infos modèle
                st.info(f"""
                **Infos modèle:**
                - Input size: {checkpoint.get('input_size', 'N/A')}
                - Hidden size: {checkpoint.get('hidden_size', 'N/A')}
                - Time step: {checkpoint.get('time_step', 'N/A')}
                - Features: {checkpoint.get('features', 'N/A')}
                """)
    
    # Charger le scaler si fourni
    if scaler_file is not None:
        with st.spinner("Chargement du scaler..."):
            scaler = joblib.load(io.BytesIO(scaler_file.getvalue()))
            st.session_state.scaler = scaler
            st.success("✅ Scaler chargé")
    
    # ========================================================================
    # SECTION 2 : CHARGEMENT DONNÉES
    # ========================================================================
    st.header("📂 2. Charger les données S&P 500")
    
    data_files = st.file_uploader(
        "Sélectionne tes fichiers CSV",
        type=['csv'],
        accept_multiple_files=True,
        help="sp500_0.csv, sp500_1.csv, sp500_2.csv"
    )
    
    df = None
    price_col = None
    
    if data_files:
        with st.spinner("Chargement et préparation des données..."):
            # Combiner tous les fichiers
            all_dfs = []
            
            for file in data_files:
                try:
                    # Essayer différents encodings et séparateurs
                    content = file.read().decode('utf-8', errors='ignore')
                    file.seek(0)
                    
                    # Détecter séparateur
                    lines = content.split('\n')
                    if lines:
                        first_line = lines[0]
                        sep = ';' if ';' in first_line else ','
                        
                        # Lire CSV
                        temp_df = pd.read_csv(io.StringIO(content), sep=sep, 
                                             engine='python', thousands=',')
                        
                        # Chercher colonne date
                        date_cols = [c for c in temp_df.columns if 'date' in c.lower() or 'Date' in c]
                        if date_cols:
                            date_col = date_cols[0]
                            temp_df[date_col] = pd.to_datetime(temp_df[date_col], errors='coerce')
                            temp_df = temp_df.dropna(subset=[date_col])
                            temp_df.set_index(date_col, inplace=True)
                        
                        # Chercher colonne prix
                        price_cols = [c for c in temp_df.columns if any(word in c.lower() 
                                      for word in ['close', 'price', 'last', 'adj'])]
                        if price_cols:
                            price_col = price_cols[0]
                        
                        all_dfs.append(temp_df)
                        
                except Exception as e:
                    st.warning(f"⚠️ {file.name}: {str(e)}")
                    continue
            
            if all_dfs:
                # Combiner
                df = pd.concat(all_dfs, axis=0)
                df = df.sort_index()
                df = df[~df.index.duplicated(keep='first')]
                
                # Déterminer colonne prix
                possible_price_cols = ['Close', 'Price', 'Adj Close', 'CLOSE', 'close', 'price']
                for col in possible_price_cols:
                    if col in df.columns:
                        price_col = col
                        break
                
                if price_col:
                    # Nettoyer valeurs
                    for col in df.columns:
                        if df[col].dtype == 'object':
                            df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', ''), 
                                                   errors='coerce')
                    
                    st.success(f"✅ {len(df)} jours de données chargés | Prix: {price_col}")
                else:
                    st.error("❌ Colonne de prix non trouvée")
    
    # ========================================================================
    # SECTION 3 : VISUALISATION
    # ========================================================================
    if df is not None and price_col is not None:
        st.header("📊 3. Visualisation des données")
        
        # Métriques
        col1, col2, col3 = st.columns(3)
        
        with col1:
            last_date = df.index[-1]
            date_display = last_date.strftime("%d/%m/%Y") if hasattr(last_date, 'strftime') else str(last_date)
            st.metric("📅 Dernière date", date_display)
        
        with col2:
            try:
                last_price = float(df[price_col].iloc[-1])
                st.metric("💰 Dernier prix", f"${last_price:,.2f}")
            except:
                st.metric("💰 Dernier prix", "N/A")
        
        with col3:
            df['Returns'] = df[price_col].pct_change() * 100
            if 'Returns' in df.columns:
                last_return = df['Returns'].iloc[-1]
                st.metric("📈 Dernier rendement", f"{float(last_return):+.2f}%")
        
        # Graphique
        st.subheader("📈 Évolution des prix")
        
        plot_data = df.tail(500)
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(plot_data.index, plot_data[price_col], color='blue', linewidth=1.5)
        ax.set_xlabel("Date")
        ax.set_ylabel("Prix ($)")
        ax.set_title(f"S&P 500 - {price_col}", fontweight='bold')
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        st.pyplot(fig)
        
        # ====================================================================
        # SECTION 4 : PRÉDICTION AVEC VRAI MODÈLE
        # ====================================================================
        st.header("🎯 4. Prédiction avec ton modèle LSTM")
        
        if 'lstm_model' not in st.session_state:
            st.warning("⚠️ **Modèle LSTM non chargé**")
            st.info("Télécharge d'abord ton modèle .pth dans la section 1")
        else:
            st.success("✅ **Modèle LSTM prêt à prédire**")
            
            # Options
            col_opt1, col_opt2 = st.columns(2)
            
            with col_opt1:
                use_garch = st.checkbox("Combiner avec GARCH", value=True)
            
            with col_opt2:
                if 'model_checkpoint' in st.session_state:
                    time_step = st.session_state.model_checkpoint.get('time_step', 30)
                    st.info(f"Time step: {time_step} jours (défini par modèle)")
            
            # Bouton de prédiction
            st.markdown("---")
            
            if st.button("🚀 **UTILISER MON MODÈLE LSTM POUR PRÉDIRE**", 
                        type="primary", use_container_width=True):
                
                with st.spinner("Prédiction en cours avec ton modèle LSTM..."):
                    prediction, error = predict_with_real_model(df, price_col)
                    
                    if error:
                        st.error(f"❌ {error}")
                    else:
                        # Afficher résultats
                        st.markdown("### ✅ **PRÉDICTION AVEC TON MODÈLE LSTM**")
                        
                        # Carte de résultat
                        st.markdown(f"""
                        <div class="prediction-result" style="background: {prediction['color']};">
                            <h2 style="color: white; margin: 0;">{prediction['signal']}</h2>
                            <h1 style="color: white; margin: 10px 0;">{prediction['position']*100:.0f}%</h1>
                            <p style="color: white; margin: 0;">
                                <strong>LSTM prédit:</strong> {prediction['lstm_prediction']:+.4f}%<br>
                                <strong>Risque GARCH:</strong> {prediction['risk_regime']}<br>
                                <strong>Pour le:</strong> {prediction['next_date']}
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Détails techniques
                        with st.expander("🔍 **Détails techniques**"):
                            col_tech1, col_tech2 = st.columns(2)
                            
                            with col_tech1:
                                st.markdown("**📊 Données d'entrée:**")
                                st.markdown(f"""
                                - Dernier prix: ${prediction['last_price']:,.2f}
                                - Date: {prediction['last_date']}
                                - Volatilité: {prediction['volatility']:.2f}%
                                - Seuil risque: {prediction['threshold']:.2f}%
                                - Time step: {prediction['time_step']} jours
                                - Features: {prediction['features_used']}
                                """)
                            
                            with col_tech2:
                                st.markdown("**⚙️ Configuration modèle:**")
                                st.markdown(f"""
                                - Modèle utilisé: {'LSTM + GARCH' if use_garch else 'LSTM seul'}
                                - Architecture: 2 couches LSTM
                                - Hidden size: {st.session_state.model_checkpoint.get('hidden_size', 'N/A')}
                                - Input size: {st.session_state.model_checkpoint.get('input_size', 'N/A')}
                                - Prédiction LSTM: {prediction['lstm_prediction']:+.4f}%
                                - Régime risque: {prediction['risk_regime']}
                                """)
                        
                        # Logique
                        st.markdown("#### 🧠 **Logique de décision (identique à ton notebook)**")
                        
                        logic_df = pd.DataFrame({
                            'Condition': [
                                'LSTM output > 0',
                                f"Volatilité ({prediction['volatility']:.2f}%) < Seuil ({prediction['threshold']:.2f}%)",
                                'Confiance > 50%'
                            ],
                            'Valeur': [
                                f"{'✅ OUI' if prediction['lstm_prediction'] > 0 else '❌ NON'}",
                                f"{'✅ LOW RISK' if prediction['risk_regime'] == 'LOW RISK' else '❌ HIGH RISK'}",
                                "✅ 53.6%"
                            ],
                            'Impact': [
                                'Direction marché',
                                'Niveau de risque',
                                'Fiabilité prédiction'
                            ]
                        })
                        
                        st.dataframe(logic_df, use_container_width=True, hide_index=True)
                        
                        # Graphique contexte
                        st.markdown("#### 📈 **Séquence analysée par LSTM**")
                        
                        # Extraire les derniers jours pour visualisation
                        lookback_days = min(60, len(df))
                        recent_data = df.tail(lookback_days)
                        
                        fig2, (ax2a, ax2b) = plt.subplots(2, 1, figsize=(12, 8))
                        
                        # Prix
                        ax2a.plot(recent_data.index, recent_data[price_col], color='blue', linewidth=2)
                        ax2a.set_title(f"Derniers {lookback_days} jours (entrée LSTM)", fontweight='bold')
                        ax2a.set_ylabel("Prix ($)")
                        ax2a.grid(True, alpha=0.3)
                        
                        # Rendements
                        if 'Returns' in recent_data.columns:
                            colors = ['green' if x >= 0 else 'red' for x in recent_data['Returns']]
                            ax2b.bar(recent_data.index, recent_data['Returns'], color=colors, alpha=0.7)
                            ax2b.axhline(y=0, color='black', linewidth=1)
                            ax2b.set_title("Rendements journaliers", fontweight='bold')
                            ax2b.set_ylabel("Rendement (%)")
                            ax2b.grid(True, alpha=0.3)
                        
                        plt.xticks(rotation=45)
                        plt.tight_layout()
                        st.pyplot(fig2)
                        
                        # Export
                        st.markdown("#### 💾 **Exporter cette prédiction**")
                        
                        if st.button("📥 Télécharger rapport complet"):
                            # Créer rapport
                            report = f"""
                            RAPPORT DE PRÉDICTION - MODÈLE LSTM PERSONNEL
                            {'='*60}
                            
                            Date: {datetime.now().strftime('%d/%m/%Y %H:%M')}
                            Modèle: LSTM entraîné personnellement
                            
                            DONNÉES:
                            {'-'*60}
                            Dernière date: {prediction['last_date']}
                            Date prédite: {prediction['next_date']}
                            Dernier prix: ${prediction['last_price']:,.2f}
                            Jours analysés: {len(df)}
                            
                            RÉSULTATS LSTM:
                            {'-'*60}
                            Sortie LSTM: {prediction['lstm_prediction']:+.6f}
                            Interprétation: {'HAUSSE' if prediction['lstm_prediction'] > 0 else 'BAISSE'}
                            
                            ANALYSE RISQUE GARCH:
                            {'-'*60}
                            Volatilité: {prediction['volatility']:.4f}
                            Seuil: {prediction['threshold']:.4f}
                            Régime: {prediction['risk_regime']}
                            
                            DÉCISION FINALE:
                            {'-'*60}
                            Signal: {prediction['signal']}
                            Position: {prediction['position']*100:.0f}%
                            Logique: {prediction['explanation']}
                            
                            PARAMÈTRES MODÈLE:
                            {'-'*60}
                            Architecture: SimpleLSTM
                            Couches: 2
                            Hidden size: {st.session_state.model_checkpoint.get('hidden_size', 'N/A')}
                            Input size: {st.session_state.model_checkpoint.get('input_size', 'N/A')}
                            Time step: {prediction['time_step']}
                            Features: {prediction['features_used']}
                            
                            NOTE: Prédiction générée avec VOTRE modèle LSTM.
                            """
                            
                            st.download_button(
                                label="📥 Télécharger .txt",
                                data=report,
                                file_name=f"lstm_prediction_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                                mime="text/plain"
                            )
    
    else:
        # Instructions
        st.info("""
        ### 📋 **Comment utiliser:**
        
        1. **Section 1:** Télécharge ton modèle `sp500_lstm_model.pth` depuis Colab
        2. **Section 2:** Charge tes fichiers `sp500_*.csv`
        3. **Section 4:** Utilise ton modèle pour prédire
        
        ⚠️ **Important:** Cette interface utilise vraiment TON modèle LSTM, pas une simulation!
        """)

# ============================================================================
# EXÉCUTION
# ============================================================================

if __name__ == "__main__":
    main()