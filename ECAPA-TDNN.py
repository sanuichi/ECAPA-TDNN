
import torch
import torchaudio
import numpy as np
import onnxruntime as ort
from speechbrain.pretrained import EncoderClassifier

import torchaudio

import soundfile as sf
import numpy as np

data, sr = sf.read("test.wav")

print("sr:", sr)
print("shape:", data.shape)
print("num samples:", data.shape[0])
print("duration (sec):", data.shape[0] / sr)
print("max abs:", np.max(np.abs(data)))


# -----------------------------
# Feature extractor only
# -----------------------------
classifier = EncoderClassifier.from_hparams(
    source="yangwang825/ecapa-tdnn-vox2",
    run_opts={"device": "cpu"}
)
classifier.eval()

# -----------------------------
# Load ONNX
# -----------------------------
sess = ort.InferenceSession(
    "ecapa_tdnn_vox2.onnx",
    providers=["CPUExecutionProvider"]
)

# -----------------------------
# Audio
# -----------------------------
wav, sr = torchaudio.load("test.wav")

print("raw wav shape:", wav.shape)  # ← これ必須

# ★ shape が (T, C) なら転置
if wav.dim() == 2 and wav.shape[0] > wav.shape[1]:
    wav = wav.transpose(0, 1)

# mono 化
if wav.shape[0] > 1:
    wav = wav.mean(dim=0, keepdim=True)

# resample（batch を付ける前）
if sr != 16000:
    wav = torchaudio.functional.resample(wav, sr, 16000)
    sr = 16000

print("final wav for ECAPA:", wav.shape)  # [1, T]

with torch.no_grad():
    feats = classifier.mods.compute_features(wav)  # ★そのまま渡す
    feats = classifier.mods.mean_var_norm(feats, torch.ones(1))


# feats: torch.Size([1, 1, 80, T])
print("original feats:", feats.shape)

# 1) batch, channel を削除 → [80, T]
feats2 = feats.squeeze(0).squeeze(0)
print("after squeeze:", feats2.shape)

# 2) [80, T] → [T, 80]
feats2 = feats2.transpose(0, 1)
print("after transpose:", feats2.shape)

# feats: [1, T, 80] ← すでに ONNX 用
feats_np = feats.cpu().numpy().astype(np.float32)

print("ONNX input shape:", feats_np.shape)  # (1, T, 80)


inputs = {
    "input": feats_np,
    "lengths": np.array([1.0], dtype=np.float32),
}

emb = sess.run(["embedding"], inputs)[0]
emb = emb.squeeze()
emb = emb / np.linalg.norm(emb)

print("Embedding shape:", emb.shape)


#################################################

# -----------------------------
# 特徴量
# ----------
"""
# ===============================
# 1. モデルロード
# ===============================
classifier = EncoderClassifier.from_hparams(
    source="yangwang825/ecapa-tdnn-vox2",
    run_opts={"device": "cpu"}
)

classifier.eval()

# SpeechBrain の構成
# compute_features → CMVN → embedding_model
embedding_model = classifier.mods.embedding_model
embedding_model.eval()

# ===============================
# 2. ダミー入力作成
# ===============================
# [B, T, 80]
B = 1
T = 300        # 3秒相当（可変）
F = 80

dummy_feats = torch.randn(B, T, F, dtype=torch.float32)

# ECAPA は length を使う
dummy_lengths = torch.ones(B, dtype=torch.float32)

# ===============================
# 3. ラッパーモデル作成（重要）
# ===============================
class ECAPAWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, lengths):
        # x: [B, T, 80]
        # lengths: [B]
        emb = self.model(x, lengths)
        return emb

wrapper = ECAPAWrapper(embedding_model)
wrapper.eval()

# ===============================
# 4. ONNX Export
# ===============================
torch.onnx.export(
    wrapper,
    (dummy_feats, dummy_lengths),
    "ecapa_tdnn_vox2.onnx",
    opset_version=17,
    input_names=["input", "lengths"],
    output_names=["embedding"],
    dynamic_axes={
        "input": {1: "time"},       # T 可変
        "embedding": {1: "dim"}
    },
)

print("✅ Exported: ecapa_tdnn_vox2.onnx")


######################################################################
#ECAPA-TDNN の Docstring

import torch
import torch.nn.functional as F
from speechbrain.inference.speaker import EncoderClassifier

print("="*70)
print("ECAPA-TDNN のみをONNXエクスポート（メル特徴量なし）")
print("="*70)

# モデルロード
classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/ecapa-voxceleb"
)

# ============================================
# ECAPA-TDNN + L2正規化のみ
# ============================================
class ECAPA_L2Norm(torch.nn.Module):
    
    def __init__(self, embedding_model):
        super().__init__()
        self.embedding_model = embedding_model
        
        self.eval()
        for param in self.parameters():
            param.requires_grad = False
    
    def forward(self, features):
        Args:
            features: [batch, time, 80] メル特徴量
        Returns:
            embedding: [batch, 192] L2正規化済み埋め込み
        # ECAPA-TDNNで埋め込み抽出
        embeddings = self.embedding_model(features)
        
        # 次元整理
        if embeddings.dim() == 3:
            embeddings = embeddings.squeeze(1)
        
        # L2正規化
        embeddings = F.normalize(embeddings, p=2, dim=1)
        
        return embeddings

# モデル作成
model = ECAPA_L2Norm(classifier.mods.embedding_model)

print("✅ モデル作成完了（ECAPA-TDNN + L2正規化のみ）")

# ============================================
# テスト
# ============================================
print("\n🧪 動作テスト:")

# ダミーのメル特徴量
test_features = torch.randn(1, 300, 80)

with torch.no_grad():
    output = model(test_features)

print(f"  入力（メル特徴量）: {test_features.shape}")
print(f"  出力（埋め込み）: {output.shape}")
print(f"  norm: {output.norm(dim=1).item():.6f}")
print(f"  std: {output.std().item():.6f}")

if abs(output.norm(dim=1).item() - 1.0) < 0.001:
    print("  ✅ L2正規化が適用されています")
else:
    print("  ❌ 正規化に失敗")
    exit(1)

# ============================================
# ONNXエクスポート
# ============================================
print("\n📦 ONNXエクスポート中...")

dummy_features = torch.randn(1, 300, 80)

torch.onnx.export(
    model,
    dummy_features,
    "ecapa_features_to_embedding.onnx",
    export_params=True,
    opset_version=14,
    do_constant_folding=True,
    input_names=['features'],
    output_names=['embedding'],
    dynamic_axes={
        'features': {1: 'time'},  # 時間軸のみ可変
        'embedding': {}
    },
    verbose=False
)

import os
size_mb = os.path.getsize("ecapa_features_to_embedding.onnx") / 1024 / 1024
print(f"✅ エクスポート完了: ecapa_features_to_embedding.onnx ({size_mb:.2f} MB)")

# ============================================
# ONNX検証
# ============================================
print("\n🔍 ONNX検証:")
import onnxruntime as ort
import numpy as np

session = ort.InferenceSession("ecapa_features_to_embedding.onnx")

# テスト
test_np = dummy_features.numpy()
onnx_out = session.run(None, {'features': test_np})[0]

print(f"  ONNX出力shape: {onnx_out.shape}")
print(f"  ONNX norm: {np.linalg.norm(onnx_out, axis=1)[0]:.6f}")
print(f"  ONNX std: {onnx_out.std():.6f}")

# PyTorchと比較
with torch.no_grad():
    torch_out = model(dummy_features).numpy()

diff = np.abs(torch_out - onnx_out).max()
print(f"  PyTorch vs ONNX 誤差: {diff:.6f}")

if diff < 0.01 and abs(np.linalg.norm(onnx_out, axis=1)[0] - 1.0) < 0.001:
    print("\n✅ ONNXが正常に動作しています")
else:
    print("\n⚠️ 問題があります")

# ============================================
# ランダム特徴量でテスト
# ============================================
print("\n🧪 ランダム特徴量でテスト:")

test_features = [
    torch.randn(1, 300, 80),
    torch.randn(1, 300, 80),
    torch.randn(1, 300, 80),
]

embeddings = []
for i, feat in enumerate(test_features):
    emb = session.run(None, {'features': feat.numpy()})[0][0]
    embeddings.append(emb)
    print(f"  特徴量{i+1}: norm={np.linalg.norm(emb):.6f}")

# 類似度
sim_01 = np.dot(embeddings[0], embeddings[1])
sim_12 = np.dot(embeddings[1], embeddings[2])

print(f"\nランダム特徴量間の類似度:")
print(f"  0-1: {sim_01:.4f}")
print(f"  1-2: {sim_12:.4f}")

if sim_01 < 0.5 and sim_12 < 0.5:
    print("  ✅ 異なる特徴量で異なる埋め込み（正常）")
else:
    print("  ⚠️ 類似度が高い")

print("\n" + "="*70)
print("完了")
print("="*70)
#############################################################################################

#解決策：分類層を除去したONNXを作成

import torch
import torch.nn.functional as F
from speechbrain.inference.speaker import EncoderClassifier

print("="*70)
print("分類層を除去したONNXエクスポート")
print("="*70)

# ============================================
# 1. モデルをロード
# ============================================
classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/ecapa-voxceleb"
)

print("\n📊 元のモジュール構成:")
for name, module in classifier.mods.items():
    num_params = sum(p.numel() for p in module.parameters()) if hasattr(module, 'parameters') else 0
    print(f"  {name}: {num_params:,} パラメータ")

# ============================================
# 2. 埋め込み抽出器のみを取り出す
# ============================================
print("\n🔧 埋め込み抽出器のみを抽出中...")

class PureEmbeddingExtractor(torch.nn.Module):
    
    def __init__(self, fbank, ecapa):
        super().__init__()
        self.fbank = fbank
        self.ecapa = ecapa
        
        # evalモードに固定
        self.fbank.eval()
        self.ecapa.eval()
        
        for param in self.parameters():
            param.requires_grad = False
    
    def forward(self, features):
        Args:
            features: [batch, time, 80] メル特徴量
        Returns:
            embedding: [batch, 192] L2正規化済み埋め込み
        # ECAPA-TDNNで埋め込み抽出
        embedding = self.ecapa(features)
        
        # 形状整理
        if embedding.dim() == 3:
            embedding = embedding.squeeze(1)
        
        # L2正規化
        norm = torch.sqrt(torch.sum(embedding * embedding, dim=1, keepdim=True) + 1e-12)
        embedding = embedding / norm
        
        return embedding

# 純粋な埋め込み抽出器を作成
pure_extractor = PureEmbeddingExtractor(
    classifier.mods.compute_features,
    classifier.mods.embedding_model
)
pure_extractor.eval()

print("✅ 純粋な埋め込み抽出器を作成")

# パラメータ数を確認
total_params = sum(p.numel() for p in pure_extractor.parameters())
print(f"   総パラメータ数: {total_params:,}")
print(f"   → 分類層（1.4M）が除去されました")

# ============================================
# 3. 動作テスト
# ============================================
print("\n🧪 動作テスト:")

# ダミー入力
test_input = torch.randn(1, 300, 80)

with torch.no_grad():
    output = pure_extractor(test_input)

print(f"  入力: {test_input.shape}")
print(f"  出力: {output.shape}")
print(f"  norm: {output.norm(dim=1).item():.6f}")
print(f"  std: {output.std().item():.6f}")

# ============================================
# 4. ONNXエクスポート
# ============================================
print("\n📦 ONNXエクスポート中...")

dummy_input = torch.randn(1, 300, 80)

torch.onnx.export(
    pure_extractor,
    dummy_input,
    "ecapa_pure_no_classifier.onnx",
    export_params=True,
    opset_version=14,
    do_constant_folding=True,
    input_names=['features'],
    output_names=['embedding'],
    dynamic_axes={
        'features': {1: 'time'},
        'embedding': {}
    },
    verbose=False
)

import os
size_mb = os.path.getsize("ecapa_pure_no_classifier.onnx") / 1024 / 1024
print(f"✅ エクスポート完了: ecapa_pure_no_classifier.onnx")
print(f"   サイズ: {size_mb:.2f} MB")

# 元のサイズと比較
if os.path.exists("ecapa_pure_normalized.onnx"):
    old_size = os.path.getsize("ecapa_pure_normalized.onnx") / 1024 / 1024
    print(f"   元のサイズ: {old_size:.2f} MB")
    print(f"   削減: {old_size - size_mb:.2f} MB")

# ============================================
# 5. ONNX検証
# ============================================
print("\n🔍 ONNX検証:")
import onnxruntime as ort
import numpy as np

session = ort.InferenceSession("ecapa_pure_no_classifier.onnx")

# テスト
test_np = dummy_input.numpy()
onnx_out = session.run(None, {'features': test_np})[0]

with torch.no_grad():
    torch_out = pure_extractor(dummy_input).numpy()

diff = np.abs(torch_out - onnx_out).max()
print(f"  PyTorch vs ONNX 誤差: {diff:.6f}")

if diff < 0.01:
    print("  ✅ 出力が一致")

# ============================================
# 6. ランダム入力でのテスト
# ============================================
print("\n🧪 ランダム入力テスト:")

test_inputs = [
    torch.randn(1, 300, 80),
    torch.randn(1, 300, 80),
    torch.randn(1, 300, 80),
]

embeddings = []
for i, inp in enumerate(test_inputs):
    with torch.no_grad():
        emb = pure_extractor(inp)[0]
    embeddings.append(emb)
    print(f"  入力{i+1}: norm={emb.norm().item():.6f}, std={emb.std().item():.6f}")

# 類似度
sim_01 = F.cosine_similarity(embeddings[0], embeddings[1], dim=0).item()
sim_12 = F.cosine_similarity(embeddings[1], embeddings[2], dim=0).item()

print(f"\nランダム入力間の類似度:")
print(f"  0-1: {sim_01:.4f}")
print(f"  1-2: {sim_12:.4f}")

if sim_01 < 0.5 and sim_12 < 0.5:
    print("\n✅ 正常: 異なる入力で異なる出力")
    print("   → このONNXモデルは使用可能です")
else:
    print("\n⚠️ 類似度が高い - まだ問題が残っています")

print("\n" + "="*70)
print("完了")
print("="*70)

##########################################################################

from speechbrain.inference.speaker import EncoderClassifier

classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/ecapa-voxceleb"
)

print("="*70)
print("モジュールの詳細確認")
print("="*70)

print("\n=== 含まれているモジュール ===")
for name, module in classifier.mods.items():
    print(f"\n{name}:")
    print(f"  型: {type(module).__name__}")
    print(f"  クラス: {module.__class__.__module__}.{module.__class__.__name__}")
    
    # 出力次元を確認
    if hasattr(module, 'out_neurons'):
        print(f"  出力次元: {module.out_neurons}")
    
    # パラメータ数を確認
    if hasattr(module, 'parameters'):
        num_params = sum(p.numel() for p in module.parameters())
        print(f"  パラメータ数: {num_params:,}")

# ============================================
# 重要：正しいチェック方法
# ============================================
print("\n" + "="*70)
print("分類層（Classifier）の検証")
print("="*70)

# 1. モジュール名に'classifier'が含まれるか
has_classifier_module = any('classifier' in name.lower() 
                            for name in classifier.mods.keys())
print(f"\n1. モジュール名に'classifier': {has_classifier_module}")

# 2. Linear層で出力が話者数（7205）になっているか
has_speaker_classifier = False
for name, module in classifier.mods.items():
    if hasattr(module, 'out_neurons'):
        if module.out_neurons > 1000:  # 話者数は通常1000以上
            has_speaker_classifier = True
            print(f"\n2. 話者分類層を発見: {name}")
            print(f"   出力次元（話者数）: {module.out_neurons}")

if not has_speaker_classifier:
    print(f"\n2. 話者分類層: 見つかりません")

# 3. 出力の次元を確認
print("\n3. 実際の出力次元:")
import torch
test_signal = torch.randn(1, 16000)

with torch.no_grad():
    output = classifier.encode_batch(test_signal)

print(f"   出力shape: {output.shape}")
print(f"   → 埋め込み次元: {output.shape[1]}")

if output.shape[1] == 192:
    print(f"   ✅ これは埋め込みベクトル（分類層なし）")
elif output.shape[1] > 1000:
    print(f"   ❌ これは話者分類の出力（分類層あり）")

# 4. 最終層の構造を確認
print("\n4. embedding_modelの最終層:")
embedding_model = classifier.mods.embedding_model

# 最終層を探す
for name, module in embedding_model.named_modules():
    if 'fc' in name.lower() or 'linear' in name.lower():
        print(f"\n   {name}: {type(module).__name__}")
        if hasattr(module, 'out_features'):
            print(f"   出力次元: {module.out_features}")
        elif hasattr(module, 'conv'):
            if hasattr(module.conv, 'out_channels'):
                print(f"   出力チャンネル: {module.conv.out_channels}")

# ============================================
# 結論
# ============================================
print("\n" + "="*70)
print("結論")
print("="*70)

is_pure_encoder = (
    not has_speaker_classifier and 
    output.shape[1] == 192
)

if is_pure_encoder:
    print("\n✅ このモデルは純粋なEncoder（埋め込み抽出器）です")
    print("   - 話者分類層は含まれていません")
    print("   - 出力は192次元の埋め込みベクトルです")
    print("   - 任意の話者に対応可能です")
else:
    print("\n❌ このモデルには分類層が含まれています")
    print(f"   - 出力次元: {output.shape[1]}")
    print("   - 特定の話者セットに依存します")

print("\n補足:")
print(f"  クラス名が'EncoderClassifier'なのは:")
print(f"  → SpeechBrainのAPI設計上の命名")
print(f"  → 実際の構造とは関係ありません")

######################################################################


# ECAPA-TDNNだけが含まれているか確認する方法

from speechbrain.inference.speaker import EncoderClassifier

classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/ecapa-voxceleb"
)

print("=== 含まれているモジュール ===")
for name, module in classifier.mods.items():
    print(f"{name}: {type(module).__name__}")

# Classifierが含まれているかチェック
has_classifier = any('classifier' in name.lower() 
                     for name in classifier.mods.keys())
print(f"\nClassifierは含まれている？ {has_classifier}")


######################################################################

import torch
from speechbrain.inference.speaker import EncoderClassifier

# モデルロード
classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/ecapa-voxceleb"
)

ecapa = classifier.mods.embedding_model
ecapa.eval()

# ダミー入力
dummy_input = torch.randn(1, 100, 80)  # [batch, time, features]

# ONNXにエクスポート
torch.onnx.export(
    ecapa,
    dummy_input,
    "ecapa_tdnn.onnx",
    export_params=True,
    opset_version=11,
    input_names=['input'],
    output_names=['embedding'],
    dynamic_axes={
        'input': {0: 'batch_size', 1: 'time'},
        'embedding': {0: 'batch_size'}
    }
)

print("✅ ONNXモデルをエクスポート: ecapa_tdnn.onnx")

######################################################################


# モデルロード
classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/ecapa-voxceleb",
    run_opts={"device": "cpu"}
)

# # ECAPA-TDNNモデルだけを抽出
ecapa_model = classifier.mods.embedding_model
print(type(ecapa_model))  
# <class 'speechbrain.lobes.models.ECAPA_TDNN.ECAPA_TDNN'>

# このモデルを保存
torch.save(ecapa_model.state_dict(), "ecapa_tdnn_only.pth")
print("✅ ECAPA-TDNNモデルを保存: ecapa_tdnn_only.pth")


#############################################################
#方法3：ゼロからECAPA-TDNNを構築して重みをロード
import torch
import torch.nn as nn
from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN

# ECAPA-TDNNモデルを定義（VoxCelebと同じ設定）
ecapa = ECAPA_TDNN(
    input_size=80,           # メルフィルターバンクの次元数
    channels=[1024, 1024, 1024, 1024, 3072],
    kernel_sizes=[5, 3, 3, 3, 1],
    dilations=[1, 2, 3, 4, 1],
    attention_channels=128,
    lin_neurons=192          # 出力埋め込み次元数
)

# 学習済み重みをロード
checkpoint = torch.load(
    "pretrained_models/ecapa-voxceleb/embedding_model.ckpt",
    map_location="cpu"
)
ecapa.load_state_dict(checkpoint)

print("✅ 純粋なECAPA-TDNNモデルを作成")
print(ecapa)

# 推論モード
ecapa.eval()

# テスト入力（バッチサイズ1、80次元、100フレーム）
test_input = torch.randn(1, 100, 80)
with torch.no_grad():
    embedding = ecapa(test_input)
    
print(f"埋め込みの形状: {embedding.shape}")  # [1, 192]

#出力

✅ 純粋なECAPA-TDNNモデルを作成
ECAPA_TDNN(
  (blocks): ModuleList(
    (0): TDNNBlock(
      (conv): Conv1d(
        (conv): Conv1d(80, 1024, kernel_size=(5,), stride=(1,))
      )
      (activation): ReLU()
      (norm): BatchNorm1d(
        (norm): BatchNorm1d(1024, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
      )
      (dropout): Dropout1d(p=0.0, inplace=False)
    )
    (1): SERes2NetBlock(
      (tdnn1): TDNNBlock(
        (conv): Conv1d(
          (conv): Conv1d(1024, 1024, kernel_size=(1,), stride=(1,))
        )
        (activation): ReLU()
        (norm): BatchNorm1d(
          (norm): BatchNorm1d(1024, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        )
        (dropout): Dropout1d(p=0.0, inplace=False)
      )
      (res2net_block): Res2NetBlock(
        (blocks): ModuleList(
          (0-6): 7 x TDNNBlock(
            (conv): Conv1d(
              (conv): Conv1d(128, 128, kernel_size=(3,), stride=(1,), dilation=(2,))
            )
            (activation): ReLU()
            (norm): BatchNorm1d(
              (norm): BatchNorm1d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
            )
            (dropout): Dropout1d(p=0.0, inplace=False)
          )
        )
      )
      (tdnn2): TDNNBlock(
        (conv): Conv1d(
          (conv): Conv1d(1024, 1024, kernel_size=(1,), stride=(1,))
        )
        (activation): ReLU()
        (norm): BatchNorm1d(
          (norm): BatchNorm1d(1024, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        )
        (dropout): Dropout1d(p=0.0, inplace=False)
      )
      (se_block): SEBlock(
        (conv1): Conv1d(
          (conv): Conv1d(1024, 128, kernel_size=(1,), stride=(1,))
        )
        (relu): ReLU(inplace=True)
        (conv2): Conv1d(
          (conv): Conv1d(128, 1024, kernel_size=(1,), stride=(1,))
        )
        (sigmoid): Sigmoid()
      )
    )
    (2): SERes2NetBlock(
      (tdnn1): TDNNBlock(
        (conv): Conv1d(
          (conv): Conv1d(1024, 1024, kernel_size=(1,), stride=(1,))
        )
        (activation): ReLU()
        (norm): BatchNorm1d(
          (norm): BatchNorm1d(1024, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        )
        (dropout): Dropout1d(p=0.0, inplace=False)
      )
      (res2net_block): Res2NetBlock(
        (blocks): ModuleList(
          (0-6): 7 x TDNNBlock(
            (conv): Conv1d(
              (conv): Conv1d(128, 128, kernel_size=(3,), stride=(1,), dilation=(3,))
            )
            (activation): ReLU()
            (norm): BatchNorm1d(
              (norm): BatchNorm1d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
            )
            (dropout): Dropout1d(p=0.0, inplace=False)
          )
        )
      )
      (tdnn2): TDNNBlock(
        (conv): Conv1d(
          (conv): Conv1d(1024, 1024, kernel_size=(1,), stride=(1,))
        )
        (activation): ReLU()
        (norm): BatchNorm1d(
          (norm): BatchNorm1d(1024, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        )
        (dropout): Dropout1d(p=0.0, inplace=False)
      )
      (se_block): SEBlock(
        (conv1): Conv1d(
          (conv): Conv1d(1024, 128, kernel_size=(1,), stride=(1,))
        )
        (relu): ReLU(inplace=True)
        (conv2): Conv1d(
          (conv): Conv1d(128, 1024, kernel_size=(1,), stride=(1,))
        )
        (sigmoid): Sigmoid()
      )
    )
    (3): SERes2NetBlock(
      (tdnn1): TDNNBlock(
        (conv): Conv1d(
          (conv): Conv1d(1024, 1024, kernel_size=(1,), stride=(1,))
        )
        (activation): ReLU()
        (norm): BatchNorm1d(
          (norm): BatchNorm1d(1024, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        )
        (dropout): Dropout1d(p=0.0, inplace=False)
      )
      (res2net_block): Res2NetBlock(
        (blocks): ModuleList(
          (0-6): 7 x TDNNBlock(
            (conv): Conv1d(
              (conv): Conv1d(128, 128, kernel_size=(3,), stride=(1,), dilation=(4,))
            )
            (activation): ReLU()
            (norm): BatchNorm1d(
              (norm): BatchNorm1d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
            )
            (dropout): Dropout1d(p=0.0, inplace=False)
          )
        )
      )
      (tdnn2): TDNNBlock(
        (conv): Conv1d(
          (conv): Conv1d(1024, 1024, kernel_size=(1,), stride=(1,))
        )
        (activation): ReLU()
        (norm): BatchNorm1d(
          (norm): BatchNorm1d(1024, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        )
        (dropout): Dropout1d(p=0.0, inplace=False)
      )
      (se_block): SEBlock(
        (conv1): Conv1d(
          (conv): Conv1d(1024, 128, kernel_size=(1,), stride=(1,))
        )
        (relu): ReLU(inplace=True)
        (conv2): Conv1d(
          (conv): Conv1d(128, 1024, kernel_size=(1,), stride=(1,))
        )
        (sigmoid): Sigmoid()
      )
    )
  )
  (mfa): TDNNBlock(
    (conv): Conv1d(
      (conv): Conv1d(3072, 3072, kernel_size=(1,), stride=(1,))
    )
    (activation): ReLU()
    (norm): BatchNorm1d(
      (norm): BatchNorm1d(3072, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
    )
    (dropout): Dropout1d(p=0.0, inplace=False)
  )
  (asp): AttentiveStatisticsPooling(
    (tdnn): TDNNBlock(
      (conv): Conv1d(
        (conv): Conv1d(9216, 128, kernel_size=(1,), stride=(1,))
      )
      (activation): ReLU()
      (norm): BatchNorm1d(
        (norm): BatchNorm1d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
      )
      (dropout): Dropout1d(p=0.0, inplace=False)
    )
    (tanh): Tanh()
    (conv): Conv1d(
      (conv): Conv1d(128, 3072, kernel_size=(1,), stride=(1,))
    )
  )
  (asp_bn): BatchNorm1d(
    (norm): BatchNorm1d(6144, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
  )
  (fc): Conv1d(
    (conv): Conv1d(6144, 192, kernel_size=(1,), stride=(1,))
  )
)
埋め込みの形状: torch.Size([1, 1, 192])


#############################################################
#方法5：ONNXフォーマットでエクスポート
import torch
from speechbrain.inference.speaker import EncoderClassifier

# モデルロード
classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/ecapa-voxceleb"
)

ecapa = classifier.mods.embedding_model
ecapa.eval()

# ダミー入力
dummy_input = torch.randn(1, 100, 80)  # [batch, time, features]

# ONNXにエクスポート
torch.onnx.export(
    ecapa,
    dummy_input,
    "ecapa_tdnn.onnx",
    export_params=True,
    opset_version=11,
    input_names=['input'],
    output_names=['embedding'],
    dynamic_axes={
        'input': {0: 'batch_size', 1: 'time'},
        'embedding': {0: 'batch_size'}
    }
)

print("✅ ONNXモデルをエクスポート: ecapa_tdnn.onnx")

"""
