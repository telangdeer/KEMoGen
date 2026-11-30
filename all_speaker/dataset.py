"""AllSpeaker BEAT2 dataset with contiguous speaker embedding indices."""

import torch

from datasets.beat2 import BEAT2DatasetEmoDit


class BEAT2AllSpeakerDataset(BEAT2DatasetEmoDit):
    def __init__(self, cfg, split):
        super().__init__(cfg, split)
        self.speaker_ids = [int(x) for x in cfg.model.speaker_ids]
        self.speaker_to_index = {speaker_id: idx for idx, speaker_id in enumerate(self.speaker_ids)}
        if len(self.speaker_ids) != int(cfg.model.num_speakers):
            raise ValueError("model.num_speakers must equal len(model.speaker_ids)")

    def __getitem__(self, item):
        result = super().__getitem__(item)
        video_id = str(self.data_list[item]["video_id"])
        raw_id = int(video_id.split("_", 1)[0])
        if raw_id not in self.speaker_to_index:
            raise KeyError(f"Unknown speaker id {raw_id}")
        result["speaker_id"] = torch.tensor([self.speaker_to_index[raw_id]], dtype=torch.long)
        return result
