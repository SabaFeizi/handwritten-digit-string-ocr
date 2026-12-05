import argparse
from pathlib import Path

import torch

from ocr_data import grayscale, line_image
from ocr_models import (CRNN, DigitCNN, beam_decode, greedy_decode,
                        segment_predict)


def main():
    parser = argparse.ArgumentParser(description="Transcribe a cropped handwritten digit string.")
    parser.add_argument("image", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--model", choices=("crnn", "digit"), default="crnn")
    parser.add_argument("--decoder", choices=("greedy", "beam"), default="greedy")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    gray = grayscale(args.image)
    with torch.inference_mode():
        if args.model == "digit":
            model = DigitCNN().eval()
            model.load_state_dict(state)
            prediction, _ = segment_predict(model, gray, "cpu")
        else:
            model = CRNN().eval()
            model.load_state_dict(state)
            image = torch.from_numpy(line_image(gray))[None, None]
            lengths = torch.tensor([image.shape[-1] // 4])
            decoder = {"greedy": greedy_decode, "beam": beam_decode}[args.decoder]
            prediction = decoder(model(image, lengths)[0])
    print(prediction)


if __name__ == "__main__":
    main()

