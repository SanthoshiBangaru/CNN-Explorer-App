"""
CNN Explorer — Streamlit App
Run: streamlit run app.py
"""

import os
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Page config (MUST be first Streamlit call) ──────────────────────────────
st.set_page_config(
    page_title="CNN Explorer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load CSS ────────────────────────────────────────────────────────────────
def load_css():
    css_path = os.path.join(os.path.dirname(__file__), "styles.css")
    if os.path.exists(css_path):
        with open(css_path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# ── Lazy-import TF so the app opens fast ────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_tf():
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    return tf

# ── Helpers ─────────────────────────────────────────────────────────────────
DARK = "#0F1117"
CARD = "#1A1D2E"
PRIMARY = "#6C63FF"
ACCENT = "#FF6584"
SUCCESS = "#43D9AD"
MUTED = "#8892A4"

PLOTLY_TEMPLATE = dict(
    layout=go.Layout(
        paper_bgcolor=DARK,
        plot_bgcolor=CARD,
        font=dict(color="#E2E8F0", family="DM Sans"),
        xaxis=dict(gridcolor="#2A2D3E", linecolor="#2A2D3E"),
        yaxis=dict(gridcolor="#2A2D3E", linecolor="#2A2D3E"),
    )
)

def dark_fig(**kw):
    fig = go.Figure(**kw)
    fig.update_layout(
        paper_bgcolor=DARK,
        plot_bgcolor=CARD,
        font=dict(color="#E2E8F0", family="DM Sans"),
    )
    return fig

# ── Dataset loaders ──────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_mnist():
    tf = get_tf()
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train[..., np.newaxis] / 255.0
    x_test  = x_test[..., np.newaxis]  / 255.0
    return x_train, y_train, x_test, y_test, 10, [str(i) for i in range(10)]

@st.cache_data(show_spinner=False)
def load_cifar10():
    tf = get_tf()
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    x_train = x_train / 255.0
    x_test  = x_test  / 255.0
    y_train = y_train.flatten()
    y_test  = y_test.flatten()
    labels = ["airplane","automobile","bird","cat","deer",
              "dog","frog","horse","ship","truck"]
    return x_train, y_train, x_test, y_test, 10, labels

# ── Model builder ────────────────────────────────────────────────────────────
def build_model(input_shape, num_classes, num_conv_layers, filters, dropout):
    tf = get_tf()
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Input(shape=input_shape))
    for i in range(num_conv_layers):
        f = filters * (2 ** i)
        model.add(tf.keras.layers.Conv2D(f, (3,3), activation="relu", padding="same"))
        model.add(tf.keras.layers.BatchNormalization())
        model.add(tf.keras.layers.MaxPooling2D((2,2)))
    model.add(tf.keras.layers.Flatten())
    model.add(tf.keras.layers.Dense(128, activation="relu"))
    model.add(tf.keras.layers.Dropout(dropout))
    model.add(tf.keras.layers.Dense(num_classes, activation="softmax"))
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

# ── Chart helpers ────────────────────────────────────────────────────────────
def plot_history(history):
    epochs = list(range(1, len(history["accuracy"]) + 1))
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["Accuracy", "Loss"])
    # accuracy
    fig.add_trace(go.Scatter(x=epochs, y=history["accuracy"],
                             name="Train Acc", line=dict(color=PRIMARY, width=2.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=epochs, y=history["val_accuracy"],
                             name="Val Acc", line=dict(color=SUCCESS, width=2.5, dash="dash")), row=1, col=1)
    # loss
    fig.add_trace(go.Scatter(x=epochs, y=history["loss"],
                             name="Train Loss", line=dict(color=ACCENT, width=2.5)), row=1, col=2)
    fig.add_trace(go.Scatter(x=epochs, y=history["val_loss"],
                             name="Val Loss", line=dict(color="#FFB86C", width=2.5, dash="dash")), row=1, col=2)
    fig.update_layout(
        paper_bgcolor=DARK, plot_bgcolor=CARD,
        font=dict(color="#E2E8F0", family="DM Sans"),
        legend=dict(bgcolor=CARD, bordercolor="#2A2D3E"),
        height=360, margin=dict(t=40, b=20),
    )
    fig.update_xaxes(gridcolor="#2A2D3E", title_text="Epoch")
    fig.update_yaxes(gridcolor="#2A2D3E")
    return fig

def plot_confusion(cm, labels):
    fig = px.imshow(
        cm, text_auto=True,
        x=labels, y=labels,
        color_continuous_scale=[[0, CARD], [1, PRIMARY]],
        labels=dict(x="Predicted", y="Actual"),
    )
    fig.update_layout(
        paper_bgcolor=DARK, plot_bgcolor=CARD,
        font=dict(color="#E2E8F0", family="DM Sans"),
        height=420, margin=dict(t=30),
    )
    return fig

def plot_class_dist(y, labels):
    counts = np.bincount(y)
    fig = go.Figure(go.Bar(
        x=labels, y=counts,
        marker=dict(
            color=counts,
            colorscale=[[0, PRIMARY], [1, ACCENT]],
            line=dict(width=0),
        ),
    ))
    fig.update_layout(
        paper_bgcolor=DARK, plot_bgcolor=CARD,
        font=dict(color="#E2E8F0", family="DM Sans"),
        xaxis=dict(gridcolor="#2A2D3E"),
        yaxis=dict(gridcolor="#2A2D3E", title="Count"),
        height=300, margin=dict(t=10),
        showlegend=False,
    )
    return fig

def plot_sample_images(x, y, labels, n=10):
    cols = st.columns(n)
    for i in range(n):
        img = x[i]
        if img.shape[-1] == 1:
            img = img[..., 0]
            cmap = "gray"
        else:
            cmap = None
        with cols[i]:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(1.5, 1.5))
            fig.patch.set_facecolor(CARD)
            ax.set_facecolor(CARD)
            if cmap:
                ax.imshow(img, cmap=cmap)
            else:
                ax.imshow(img)
            ax.set_title(labels[y[i]], fontsize=7, color="#E2E8F0")
            ax.axis("off")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

# ── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 CNN Explorer")
    st.markdown("---")

    dataset_choice = st.selectbox(
        "📦 Dataset",
        ["MNIST (Handwritten Digits)", "CIFAR-10 (Objects)"],
    )

    st.markdown("### 🏗️ Architecture")
    num_conv  = st.slider("Conv layers",  1, 4, 2)
    filters   = st.select_slider("Base filters", [16, 32, 64, 128], value=32)
    dropout   = st.slider("Dropout", 0.0, 0.6, 0.3, step=0.05)

    st.markdown("### 🏋️ Training")
    epochs    = st.slider("Epochs",   1, 20, 5)
    batch_size= st.select_slider("Batch size", [32, 64, 128, 256], value=64)
    val_split = st.slider("Validation split", 0.1, 0.3, 0.2, step=0.05)

    st.markdown("---")
    train_btn = st.button("🚀 Train Model", use_container_width=True)

# ── HEADER ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="cnn-header">
    <h1>🧠 CNN Explorer</h1>
    <p>Build · Train · Analyse · Predict — all in one place</p>
</div>
""", unsafe_allow_html=True)

# ── TABS ─────────────────────────────────────────────────────────────────────
tab_data, tab_arch, tab_train, tab_report, tab_predict = st.tabs(
    ["📊 Dataset", "🏗️ Architecture", "📈 Training", "📋 Report", "🔍 Predict"]
)

# ════════════════════════════════════════════════════════════════════════════
#  TAB 1 — DATASET
# ════════════════════════════════════════════════════════════════════════════
with tab_data:
    st.markdown('<div class="section-title">Dataset Overview</div>', unsafe_allow_html=True)

    with st.spinner("Loading dataset…"):
        if "MNIST" in dataset_choice:
            x_tr, y_tr, x_te, y_te, n_cls, lbl = load_mnist()
        else:
            x_tr, y_tr, x_te, y_te, n_cls, lbl = load_cifar10()

    c1, c2, c3, c4 = st.columns(4)
    for col, val, lab in zip(
        [c1, c2, c3, c4],
        [len(x_tr), len(x_te), n_cls, str(x_tr.shape[1:])],
        ["Train samples", "Test samples", "Classes", "Input shape"],
    ):
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{val}</div>
            <div class="metric-label">{lab}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")
    st.markdown('<div class="section-title">Class Distribution</div>', unsafe_allow_html=True)
    st.plotly_chart(plot_class_dist(y_tr, lbl), use_container_width=True)

    st.markdown('<div class="section-title">Sample Images</div>', unsafe_allow_html=True)
    plot_sample_images(x_tr, y_tr, lbl)

# ════════════════════════════════════════════════════════════════════════════
#  TAB 2 — ARCHITECTURE
# ════════════════════════════════════════════════════════════════════════════
with tab_arch:
    st.markdown('<div class="section-title">Model Architecture</div>', unsafe_allow_html=True)

    input_shape = x_tr.shape[1:]
    model = build_model(input_shape, n_cls, num_conv, filters, dropout)

    # Capture summary
    import io
    buf = io.StringIO()
    model.summary(print_fn=lambda x: buf.write(x + "\n"))
    summary = buf.getvalue()

    st.code(summary, language="text")

    # Build model so output shapes are available (TF 2.20+)
    model.build((None,) + input_shape)

    # Layer table
    rows = []
    for layer in model.layers:
        try:
            out_shape = str(layer.output_shape)
        except AttributeError:
            out_shape = "N/A"
        rows.append({
            "Layer": layer.name,
            "Type": type(layer).__name__,
            "Output shape": out_shape,
            "Parameters": f"{layer.count_params():,}",
        })
    df_arch = pd.DataFrame(rows)
    st.dataframe(df_arch, use_container_width=True, hide_index=True)

    total_params = model.count_params()
    st.info(f"**Total parameters:** {total_params:,}  |  "
            f"**Trainable:** {sum(np.prod(v.shape) for v in model.trainable_variables):,}")

# ════════════════════════════════════════════════════════════════════════════
#  TAB 3 — TRAINING
# ════════════════════════════════════════════════════════════════════════════
with tab_train:
    st.markdown('<div class="section-title">Training</div>', unsafe_allow_html=True)

    if "history" not in st.session_state:
        st.info("👈 Configure your model in the sidebar and click **Train Model**.")

    if train_btn:
        tf = get_tf()

        # Re-build fresh model
        model = build_model(x_tr.shape[1:], n_cls, num_conv, filters, dropout)

        # Progress containers
        progress_bar = st.progress(0, text="Starting training…")
        status_text  = st.empty()
        live_chart   = st.empty()

        hist_acc, hist_val_acc = [], []
        hist_loss, hist_val_loss = [], []

        # Custom callback for live updates
        class LiveCallback(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                hist_acc.append(logs.get("accuracy", 0))
                hist_val_acc.append(logs.get("val_accuracy", 0))
                hist_loss.append(logs.get("loss", 0))
                hist_val_loss.append(logs.get("val_loss", 0))

                pct = int((epoch + 1) / epochs * 100)
                progress_bar.progress(pct, text=f"Epoch {epoch+1}/{epochs}")
                status_text.markdown(
                    f"**Acc:** `{hist_acc[-1]:.4f}`  |  "
                    f"**Val Acc:** `{hist_val_acc[-1]:.4f}`  |  "
                    f"**Loss:** `{hist_loss[-1]:.4f}`  |  "
                    f"**Val Loss:** `{hist_val_loss[-1]:.4f}`"
                )
                if len(hist_acc) > 1:
                    live_chart.plotly_chart(
                        plot_history({
                            "accuracy": hist_acc, "val_accuracy": hist_val_acc,
                            "loss": hist_loss,    "val_loss": hist_val_loss,
                        }),
                        use_container_width=True,
                    )

        history = model.fit(
            x_tr, y_tr,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=val_split,
            callbacks=[LiveCallback()],
            verbose=0,
        )

        # Evaluate
        test_loss, test_acc = model.evaluate(x_te, y_te, verbose=0)

        # Predictions for confusion matrix
        y_pred = np.argmax(model.predict(x_te, verbose=0), axis=1)

        st.session_state["history"]  = history.history
        st.session_state["model"]    = model
        st.session_state["y_pred"]   = y_pred
        st.session_state["test_acc"] = test_acc
        st.session_state["test_loss"]= test_loss
        st.session_state["lbl"]      = lbl
        st.session_state["x_te"]     = x_te
        st.session_state["y_te"]     = y_te

        progress_bar.progress(100, text="✅ Training complete!")
        st.success(f"Done! Test accuracy: **{test_acc*100:.2f}%**")

    if "history" in st.session_state:
        st.plotly_chart(
            plot_history(st.session_state["history"]),
            use_container_width=True,
        )

# ════════════════════════════════════════════════════════════════════════════
#  TAB 4 — REPORT
# ════════════════════════════════════════════════════════════════════════════
with tab_report:
    st.markdown('<div class="section-title">Model Report</div>', unsafe_allow_html=True)

    if "history" not in st.session_state:
        st.info("Train the model first to see the report.")
    else:
        from sklearn.metrics import classification_report, confusion_matrix

        h     = st.session_state["history"]
        y_pr  = st.session_state["y_pred"]
        y_te2 = st.session_state["y_te"]
        labs  = st.session_state["lbl"]
        t_acc = st.session_state["test_acc"]
        t_los = st.session_state["test_loss"]

        # Top metrics
        c1, c2, c3, c4 = st.columns(4)
        for col, val, lab in zip(
            [c1, c2, c3, c4],
            [
                f"{t_acc*100:.2f}%",
                f"{t_los:.4f}",
                f"{max(h['val_accuracy'])*100:.2f}%",
                f"{epochs}",
            ],
            ["Test Accuracy", "Test Loss", "Best Val Acc", "Epochs"],
        ):
            col.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{val}</div>
                <div class="metric-label">{lab}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("")

        # Confusion matrix
        st.markdown('<div class="section-title">Confusion Matrix</div>', unsafe_allow_html=True)
        cm = confusion_matrix(y_te2, y_pr)
        st.plotly_chart(plot_confusion(cm, labs), use_container_width=True)

        # Classification report
        st.markdown('<div class="section-title">Per-Class Report</div>', unsafe_allow_html=True)
        report = classification_report(y_te2, y_pr, target_names=labs, output_dict=True)
        df_rep = pd.DataFrame(report).T.round(3)
        st.dataframe(df_rep, use_container_width=True)

        # Per-class accuracy bar
        st.markdown('<div class="section-title">Per-Class Accuracy</div>', unsafe_allow_html=True)
        per_class = [report[l]["recall"] for l in labs]
        fig_bar = go.Figure(go.Bar(
            x=labs, y=per_class,
            text=[f"{v:.1%}" for v in per_class],
            textposition="outside",
            marker=dict(
                color=per_class,
                colorscale=[[0, ACCENT], [1, SUCCESS]],
                line=dict(width=0),
            ),
        ))
        fig_bar.update_layout(
            paper_bgcolor=DARK, plot_bgcolor=CARD,
            font=dict(color="#E2E8F0"),
            yaxis=dict(gridcolor="#2A2D3E", tickformat=".0%", range=[0, 1.1]),
            xaxis=dict(gridcolor="#2A2D3E"),
            height=320, margin=dict(t=10),
            showlegend=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # Download report
        st.markdown('<div class="section-title">Download</div>', unsafe_allow_html=True)
        report_txt = classification_report(y_te2, y_pr, target_names=labs)
        st.download_button(
            "📥 Download Classification Report",
            data=report_txt,
            file_name="cnn_report.txt",
            mime="text/plain",
        )

# ════════════════════════════════════════════════════════════════════════════
#  TAB 5 — PREDICT
# ════════════════════════════════════════════════════════════════════════════
with tab_predict:
    st.markdown('<div class="section-title">Live Prediction</div>', unsafe_allow_html=True)

    if "model" not in st.session_state:
        st.info("Train the model first to use the predictor.")
    else:
        model2 = st.session_state["model"]
        labs2  = st.session_state["lbl"]
        x_te2  = st.session_state["x_te"]
        y_te2  = st.session_state["y_te"]

        col_a, col_b = st.columns([1, 2])
        with col_a:
            idx = st.number_input(
                "Test image index", min_value=0,
                max_value=len(x_te2)-1, value=0, step=1,
            )
            pred_btn = st.button("🔍 Predict", use_container_width=True)

        if pred_btn or True:
            img = x_te2[idx]
            probs = model2.predict(img[np.newaxis], verbose=0)[0]
            pred_cls = np.argmax(probs)
            true_cls = y_te2[idx]

            with col_a:
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(3, 3))
                fig.patch.set_facecolor(CARD)
                ax.set_facecolor(CARD)
                display_img = img[..., 0] if img.shape[-1] == 1 else img
                ax.imshow(display_img, cmap="gray" if img.shape[-1] == 1 else None)
                ax.set_title(
                    f"True: {labs2[true_cls]}",
                    color="#E2E8F0", fontsize=11, pad=8,
                )
                ax.axis("off")
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

                correct = pred_cls == true_cls
                if correct:
                    st.success(f"✅ Predicted: **{labs2[pred_cls]}**")
                else:
                    st.error(f"❌ Predicted: **{labs2[pred_cls]}**  (true: {labs2[true_cls]})")

            with col_b:
                st.markdown("**Confidence per class**")
                df_prob = pd.DataFrame({
                    "Class": labs2,
                    "Confidence": probs,
                })
                fig_prob = go.Figure(go.Bar(
                    x=df_prob["Class"],
                    y=df_prob["Confidence"],
                    text=[f"{v:.1%}" for v in df_prob["Confidence"]],
                    textposition="outside",
                    marker=dict(
                        color=[PRIMARY if i == pred_cls else MUTED
                               for i in range(len(labs2))],
                        line=dict(width=0),
                    ),
                ))
                fig_prob.update_layout(
                    paper_bgcolor=DARK, plot_bgcolor=CARD,
                    font=dict(color="#E2E8F0"),
                    yaxis=dict(gridcolor="#2A2D3E", tickformat=".0%", range=[0, 1.15]),
                    xaxis=dict(gridcolor="#2A2D3E"),
                    height=300, margin=dict(t=10),
                    showlegend=False,
                )
                st.plotly_chart(fig_prob, use_container_width=True)
