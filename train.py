def run_training():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    dataset = ProteinMLMDataset()
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    model = ProteinTransformer(vocab_size=len(dataset.vocab)).to(device)
    criterion = nn.CrossEntropyLoss() # ignores -100 labels automatically
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    
    # Mixed precision setup for hardware optimization
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == 'cuda'))
    
    model.train()
    for epoch in range(3): # Short proof-of-concept run
        total_loss = 0
        for tokens, labels in dataloader:
            tokens, labels = tokens.to(device), labels.to(device)
            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
                outputs = model(tokens)
                # Reshape for CE Loss: (B*T, Vocab) vs (B*T)
                loss = criterion(outputs.view(-1, outputs.size(-1)), labels.view(-1))
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1} | Aggregated MLM Loss: {total_loss/len(dataloader):.4f}")

if __name__ == "__main__":
    run_training()
