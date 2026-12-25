import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# ==================== 1. Определение архитектуры U-Net ====================


class DoubleConv(nn.Module):
    """Двойная свертка (Conv -> BN -> ReLU) x 2"""

    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """Простая архитектура U-Net"""

    def __init__(self, in_channels=3, out_channels=1):
        super(UNet, self).__init__()

        # Encoder
        self.encoder1 = DoubleConv(in_channels, 64)
        self.encoder2 = DoubleConv(64, 128)
        self.encoder3 = DoubleConv(128, 256)
        self.encoder4 = DoubleConv(256, 512)

        # Bottleneck
        self.bottleneck = DoubleConv(512, 1024)

        # Decoder
        self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.decoder4 = DoubleConv(1024, 512)

        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.decoder3 = DoubleConv(512, 256)

        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.decoder2 = DoubleConv(256, 128)

        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.decoder1 = DoubleConv(128, 64)

        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool(enc1))
        enc3 = self.encoder3(self.pool(enc2))
        enc4 = self.encoder4(self.pool(enc3))

        bottleneck = self.bottleneck(self.pool(enc4))

        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat([dec4, enc4], dim=1)
        dec4 = self.decoder4(dec4)

        dec3 = self.upconv3(dec4)
        dec3 = torch.cat([dec3, enc3], dim=1)
        dec3 = self.decoder3(dec3)

        dec2 = self.upconv2(dec3)
        dec2 = torch.cat([dec2, enc2], dim=1)
        dec2 = self.decoder2(dec2)

        dec1 = self.upconv1(dec2)
        dec1 = torch.cat([dec1, enc1], dim=1)
        dec1 = self.decoder1(dec1)

        return self.final_conv(dec1)


# ==================== 2. Синтетический датасет ====================


class SyntheticDataset(Dataset):
    """Создает синтетические данные, где объекты ЕСТЬ на картинке"""

    def __init__(self, num_samples=100, img_size=128):
        self.num_samples = num_samples
        self.img_size = img_size
        self.images = []
        self.masks = []

        for _ in range(num_samples):
            # 1. Создаем базовый шум (фон)
            image = np.random.rand(img_size, img_size, 3).astype(np.float32) * 0.5

            # 2. Создаем пустую маску
            mask = np.zeros((img_size, img_size), dtype=np.float32)

            num_circles = np.random.randint(1, 4)

            for _ in range(num_circles):
                center_x = np.random.randint(20, img_size - 20)
                center_y = np.random.randint(20, img_size - 20)
                radius = np.random.randint(10, 25)

                # Рисуем круг на МАСКЕ
                y, x = np.ogrid[:img_size, :img_size]
                circle_mask = (x - center_x) ** 2 + (y - center_y) ** 2 <= radius**2
                mask[circle_mask] = 1.0

                # !!! ГЛАВНОЕ ИЗМЕНЕНИЕ !!!
                # Рисуем этот же круг на КАРТИНКЕ, чтобы модель могла его увидеть
                # Делаем круги ярче фона, чтобы был контраст
                image[circle_mask] = np.random.uniform(0.7, 1.0, size=(3,))

            self.images.append(image)
            self.masks.append(mask)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        image = self.images[idx]
        mask = self.masks[idx]

        # HWC -> CHW для PyTorch
        image = torch.from_numpy(image.transpose(2, 0, 1))
        mask = torch.from_numpy(mask).unsqueeze(0)

        return image, mask


# ==================== 3. Датасет дорог ====================


class RoadsDataset(Dataset):
    def __init__(self, root_dir, split="train_set", img_size=256, augment=False):
        self.root_dir = Path(root_dir).resolve()
        self.split = split
        self.img_size = img_size
        self.augment = augment

        self.sat_dir = self.root_dir / split / "sat"
        self.map_dir = self.root_dir / split / "map"

        if not self.sat_dir.exists() or not self.map_dir.exists():
            raise FileNotFoundError(
                f"Папки не найдены:\n{self.sat_dir}\n{self.map_dir}"
            )

        # Собираем только полные пары .png файлов
        sat_files = sorted(f.name for f in self.sat_dir.glob("*.png"))
        map_files = sorted(f.name for f in self.map_dir.glob("*.png"))
        self.valid_filenames = sorted(set(sat_files) & set(map_files))

        if not self.valid_filenames:
            raise ValueError(f"Нет совпадающих пар в {split}!")

        print(f"[{split}] Найдено {len(self.valid_filenames)} пар")

        # Базовая предобработка (одинаковая для train и val)
        self.base_transform = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
            ]
        )

        # Аугментации ТОЛЬКО для обучения
        self.augment_transform = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.3),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
            ]
        )

    def __len__(self):
        return len(self.valid_filenames)

    def __getitem__(self, idx):
        filename = self.valid_filenames[idx]

        # Чтение с диска каждый раз (кэш убран)
        sat_img = Image.open(self.sat_dir / filename).convert("RGB")
        map_img = Image.open(self.map_dir / filename).convert("L")

        # Применяем базовую предобработку
        sat_tensor = self.base_transform(sat_img)
        map_tensor = self.base_transform(map_img)

        # Применяем аугментации ТОЛЬКО если это обучение
        if self.augment:
            # 🔑 КРИТИЧЕСКИ ВАЖНО: Синхронизируем случайность для маски и картинки
            seed = random.randint(0, 2**31 - 1)

            torch.manual_seed(seed)
            sat_tensor = self.augment_transform(sat_tensor)

            torch.manual_seed(seed)
            map_tensor = self.augment_transform(map_tensor)

        # Маска должна быть бинарной (0 или 1)
        map_tensor = (map_tensor > 0.5).float()

        return sat_tensor, map_tensor


# ==================== 3. Функции потерь ====================


def dice_loss(pred, target, smooth=1e-6):
    pred = torch.sigmoid(pred)
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return 1 - dice


# ==================== 4. Визуализация ====================


def visualize_results(model, test_dataset, device="cpu", num_samples=5):
    model.eval()
    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5 * num_samples))

    with torch.no_grad():
        for i in range(num_samples):
            image, mask = test_dataset[i]
            input_tensor = image.unsqueeze(0).to(device)

            output = model(input_tensor)
            # Исправление: .float() для совместимости с matplotlib после autocast
            pred_mask = torch.sigmoid(output).squeeze().cpu().float().numpy()

            img_display = image.squeeze().permute(1, 2, 0).cpu().numpy()
            mask_display = mask.squeeze().cpu().numpy()

            axes[i, 0].imshow(img_display)
            axes[i, 0].set_title("Input Image")
            axes[i, 0].axis("off")

            axes[i, 1].imshow(mask_display, cmap="gray")
            axes[i, 1].set_title("Ground Truth")
            axes[i, 1].axis("off")

            axes[i, 2].imshow(pred_mask, cmap="gray")
            axes[i, 2].set_title("Prediction")
            axes[i, 2].axis("off")

    plt.tight_layout()
    plt.savefig("unet_results.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Результаты сохранены в 'unet_results.png'")


def plot_training_history(train_losses, val_ious):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(train_losses, "b-", label="Train Loss")
    ax1.set_title("Training Loss")
    ax1.legend()
    ax2.plot(val_ious, "g-", label="Val IoU")
    ax2.set_title("Validation IoU")
    ax2.legend()
    plt.tight_layout()
    plt.savefig("training_history.png", dpi=150, bbox_inches="tight")
    plt.show()


# ==================== 5. Основная функция (Исправленная) ====================


def main():
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ✅ ИСПРАВЛЕНО: Размер 256 вместо 128
    IMG_SIZE = 256
    BATCH_SIZE = 4
    NUM_WORKERS = 0  # При прямом чтении с диска лучше 0 воркеров
    EPOCHS = 25  # Для реальных данных нужно больше эпох
    ROOT_DIR = "d:\\Projects\\Python\\unet_train"

    best_val_iou = 0.0
    print(f"Using device: {DEVICE} | Img Size: {IMG_SIZE}x{IMG_SIZE}")

    # ✅ ДВА НЕЗАВИСИМЫХ ДАТАСЕТА
    train_dataset = RoadsDataset(
        root_dir=ROOT_DIR,
        split="train_set",
        img_size=IMG_SIZE,
        augment=True,  # Включаем аугментации для обучения
    )

    val_dataset = RoadsDataset(
        root_dir=ROOT_DIR,
        split="val_set",
        img_size=IMG_SIZE,
        augment=False,  # ❌ ЗАПРЕЩЕНО для валидации!
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=False,
    )

    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = UNet(in_channels=3, out_channels=1).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")

    # ✅ БЛОК ЗАГРУЗКИ МОДЕЛИ И МЕТРИК
    best_val_iou = 0.0
    start_epoch = 0

    if os.path.exists("unet_model_best.pth"):
        print(f"🔄 Загрузка сохраненной модели...")
        checkpoint = torch.load(
            "unet_model_best.pth", map_location=DEVICE, weights_only=False
        )

        # Если сохранили только state_dict
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
            best_val_iou = checkpoint.get("val_iou", 0.0)
            start_epoch = checkpoint.get("epoch", 0) + 1
            print(f"   ✅ Загружена эпоха {start_epoch}, Val IoU: {best_val_iou:.4f}")
        else:
            # Если сохранили просто state_dict без мета-информации
            model.load_state_dict(checkpoint)
            print(f"   ⚠️ Загружены только веса модели (без метрик)")

    # Обновляем EPOCHS, чтобы обучиться ровно столько, сколько планировали
    total_epochs = EPOCHS  # Или ваше целевое количество
    epochs_to_train = max(0, total_epochs - start_epoch)
    print(f"🎯 План: обучить еще {epochs_to_train} эпох (итого {total_epochs})\n")

    train_losses = []
    val_ious = []

    # Если загружали историю, можно догрузить и её (опционально)
    # if os.path.exists("training_history.npy"): ...

    print("Начинаем обучение...")
    model.train()

    for epoch in range(start_epoch, total_epochs):
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}", unit="batch")
        running_loss = 0.0

        for batch_idx, (images, masks) in enumerate(pbar):
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = dice_loss(outputs, masks)

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            current_loss = loss.item()
            running_loss += current_loss
            pbar.set_postfix({"loss": f"{current_loss:.4f}"})

        avg_loss = running_loss / len(train_loader)

        # Валидация БЕЗ аугментаций
        model.eval()
        val_iou_sum = 0
        with torch.no_grad():
            v_pbar = tqdm(val_loader, desc="Validation", leave=False, unit="batch")
            for v_img, v_mask in v_pbar:
                v_img = v_img.to(DEVICE)
                v_mask = v_mask.to(DEVICE)
                v_out = model(v_img)
                pred_bin = (torch.sigmoid(v_out) > 0.5).float()
                intersect = (pred_bin * v_mask).sum()
                union = pred_bin.sum() + v_mask.sum() - intersect
                val_iou_sum += (intersect / (union + 1e-6)).item()

        avg_val_iou = val_iou_sum / len(val_loader)
        model.train()

        train_losses.append(avg_loss)
        val_ious.append(avg_val_iou)

        print(
            f"\n✅ Epoch {epoch + 1} | Train Loss: {avg_loss:.4f} | Val IoU: {avg_val_iou:.4f}\n"
        )

        if avg_val_iou > best_val_iou:
            best_val_iou = avg_val_iou
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_iou": avg_val_iou,
                    "train_loss": avg_loss,
                },
                "unet_model_best.pth",
            )
            print(
                f"🏆 Новая лучшая модель! Epoch {epoch + 1}, Val IoU: {best_val_iou:.4f}"
            )

    torch.save(model.state_dict(), "unet_model.pth")
    print("Модель сохранена.")

    plot_training_history(train_losses, val_ious)
    visualize_results(model, val_dataset, device=DEVICE, num_samples=5)


if __name__ == "__main__":
    main()
