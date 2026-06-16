class ProteinMLMDataset(Dataset):
    def __init__(self, num_samples=1000, max_length=128):
        # Standard 20 amino acids + special tokens
        self.amino_acids = list("ACDEFGHIKLMNPQRSTVWY")
        self.vocab = {tok: idx for idx, tok in enumerate(["[PAD]", "[MASK]", "[UNK]"] + self.amino_acids)}
        self.inv_vocab = {idx: tok for tok, idx in self.vocab.items()}
        self.max_length = max_length
        
        # FIX: Generate valid synthetic amino acid string sequences safely
        self.data = []
        for _ in range(num_samples):
            random_length = torch.randint(20, max_length + 1, (1,)).item()
            # Randomly select characters from the amino_acids list
            seq = "".join([self.amino_acids[torch.randint(0, 20, (1,)).item()] for _ in range(random_length)])
            self.data.append(seq)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        seq = self.data[idx]
        tokens = [self.vocab.get(aa, self.vocab["[UNK]"]) for aa in seq]
        
        # Truncate/Pad
        if len(tokens) < self.max_length:
            tokens += [self.vocab["[PAD]"]] * (self.max_length - len(tokens))
        else:
            tokens = tokens[:self.max_length]
            
        tokens = torch.tensor(tokens, dtype=torch.long)
        labels = tokens.clone()
        
        # 15% Dynamic Masking Strategy (Standard BERT/ESM style)
        rand = torch.rand(tokens.shape)
        mask_arr = (rand < 0.15) * (tokens != self.vocab["[PAD]"])
        
        labels[~mask_arr] = -100  # PyTorch CrossEntropy ignores -100
        tokens[mask_arr] = self.vocab["[MASK]"]
        
        return tokens, labels
