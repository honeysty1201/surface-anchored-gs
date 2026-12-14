"""OpenCLIP ViT-B-16 (laion2b_s34b_b88k), the encoder of LangSplat, THGS and the other LERF-OVS methods."""
import open_clip
import torch
import torch.nn.functional as F

CANONICAL = ['object', 'things', 'stuff', 'texture']


class Clip:
    def __init__(self):
        name = 'ViT-B-16'
        self.model = open_clip.create_model_and_transforms(name, pretrained='laion2b_s34b_b88k', precision='fp16')[0].eval().cuda()
        self.tokenizer = open_clip.get_tokenizer(name)
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device='cuda')[:, None, None]
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device='cuda')[:, None, None]

    @torch.no_grad()
    def image(self, tiles):
        """(n, 3, 224, 224) RGB in [0, 1] -> (n, 512), normalised, fp16."""
        return F.normalize(self.model.encode_image(((tiles - self.mean) / self.std).half()), dim=-1)

    @torch.no_grad()
    def text(self, phrase):
        """(1 + 4, 512): the phrase and the canonical phrases, normalised."""
        return F.normalize(self.model.encode_text(self.tokenizer([phrase] + CANONICAL).cuda()).float(), dim=-1)
