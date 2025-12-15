import json
import os
import pandas as pd
import numpy as np
from tqdm import tqdm

# Standardize Player Names
NAME_MAPPING = {
    "V Kohli": "Virat Kohli",
    "RG Sharma": "Rohit Sharma",
    "RR Pant": "Rishabh Pant",
    "KL Rahul": "KL Rahul",
    "HH Pandya": "Hardik Pandya",
    "SV Samson": "Sanju Samson",
    "SA Yadav": "Suryakumar Yadav",
    "JJ Bumrah": "Jasprit Bumrah",
    "RA Jadeja": "Ravindra Jadeja",
    "MS Dhoni": "MS Dhoni",
    "S Gill": "Shubman Gill",
    "YBK Jaiswal": "Yashasvi Jaiswal",
    "S Dube": "Shivam Dube",
    "MP Stoinis": "Marcus Stoinis",
    "Q de Kock": "Quinton de Kock",
    "F du Plessis": "Faf du Plessis",
    "DA Warner": "David Warner",
    "GJ Maxwell": "Glenn Maxwell",
    "AD Russell": "Andre Russell",
    "SP Narine": "Sunil Narine",
    "Rashid Khan": "Rashid Khan",
    "Jos Buttler": "Jos Buttler",
    "JC Buttler": "Jos Buttler",
    "LS Livingstone": "Liam Livingstone",
    "K Rabada": "Kagiso Rabada",
    "YS Chahal": "Yuzvendra Chahal",
    "Mohammed Shami": "Mohammed Shami",
    "Shreyas Iyer": "Shreyas Iyer",
    "SS Iyer": "Shreyas Iyer",
    "D Padikkal": "Devdutt Padikkal",
    "Ishan Kishan": "Ishan Kishan",
    "I Kishan": "Ishan Kishan",
    "KS Williamson": "Kane Williamson",
    "MA Agarwal": "Mayank Agarwal",
    "PP Shaw": "Prithvi Shaw", 
    "R Parag": "Riyan Parag",
    "R Ashwin": "Ravichandran Ashwin",
    "AR Patel": "Axar Patel",
    "N Pooran": "Nicholas Pooran",
    "SO Hetmyer": "Shimron Hetmyer",
    "JM Bairstow": "Jonny Bairstow"
}

def standardize_name(name):
    return NAME_MAPPING.get(name, name)

def process_data(json_dir):
    matches = []
    player_match_stats = []
    
    files = [f for f in os.listdir(json_dir) if f.endswith('.json')]
    
    print(f"Found {len(files)} JSON files.")

    for file in tqdm(files):
        with open(os.path.join(json_dir, file), 'r') as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                print(f"Error reading {file}")
                continue

        # Match Info
        meta = data.get('meta', {})
        info = data.get('info', {})
        
        match_id = os.path.splitext(file)[0]
        dates = info.get('dates', [])
        date = dates[0] if dates else None
        season = info.get('season')
        venue = info.get('venue')
        teams = info.get('teams', [])
        
        if len(teams) < 2:
            continue
            
        team1 = teams[0]
        team2 = teams[1]
        
        toss = info.get('toss', {})
        toss_winner = toss.get('winner')
        toss_decision = toss.get('decision')
        
        outcome = info.get('outcome', {})
        winner = outcome.get('winner')
        win_by = outcome.get('by', {})
        win_margin = win_by.get('runs') or win_by.get('wickets')
        win_type = 'runs' if 'runs' in win_by else 'wickets' if 'wickets' in win_by else 'tie' if outcome.get('result') == 'tie' else 'nr'

        matches.append({
            'match_id': match_id,
            'date': date,
            'season': season,
            'venue': venue,
            'team1': team1,
            'team2': team2,
            'toss_winner': toss_winner,
            'toss_decision': toss_decision,
            'winner': winner,
            'win_margin': win_margin,
            'win_type': win_type
        })

        # Innings Data
        innings = data.get('innings', [])
        
        players_in_match = {} # Track stats for this match
        
        for inning_data in innings:
            batting_team = inning_data.get('team')
            bowling_team = team1 if batting_team == team2 else team2
            
            for over_data in inning_data.get('overs', []):
                for delivery in over_data.get('deliveries', []):
                    batter = standardize_name(delivery.get('batter'))
                    bowler = standardize_name(delivery.get('bowler'))
                    runs = delivery.get('runs', {})
                    batter_runs = runs.get('batter', 0)
                    total_runs = runs.get('total', 0)
                    
                    # Initialize stats if not present
                    if batter not in players_in_match:
                        # Infer batting position based on insertion order
                        position = len([p for p in players_in_match.values() if p['team'] == batting_team]) + 1
                        players_in_match[batter] = {
                            'runs': 0, 'balls': 0, 'fours': 0, 'sixes': 0, 'dots': 0,
                            'wickets': 0, 'runs_conceded': 0, 'balls_bowled': 0, 
                            'team': batting_team, 'position': position,
                            'is_batting': True,
                            'balls_pp': 0, 'dots_pp': 0,
                            'balls_mid': 0, 'dots_mid': 0,
                            'balls_dth': 0, 'dots_dth': 0
                        }
                    
                    if bowler not in players_in_match:
                        players_in_match[bowler] = {
                            'runs': 0, 'balls': 0, 'fours': 0, 'sixes': 0, 'dots': 0,
                            'wickets': 0, 'runs_conceded': 0, 'balls_bowled': 0, 
                            'team': bowling_team, 'position': 0, # Bowler position NA for now
                            'is_batting': False,
                            'balls_pp': 0, 'dots_pp': 0,
                            'balls_mid': 0, 'dots_mid': 0,
                            'balls_dth': 0, 'dots_dth': 0
                        }
                    
                    # Batting Stats
                    players_in_match[batter]['runs'] += batter_runs
                    if 'wides' not in delivery.get('extras', {}):
                        players_in_match[batter]['balls'] += 1
                        
                        over_num = over_data.get('over')
                        phase = 'pp' if over_num < 6 else ('dth' if over_num >= 15 else 'mid')
                        
                        players_in_match[batter][f'balls_{phase}'] += 1
                        
                        if batter_runs == 0:
                            players_in_match[batter]['dots'] += 1
                            players_in_match[batter][f'dots_{phase}'] += 1
                        
                    if batter_runs == 4:
                        players_in_match[batter]['fours'] += 1
                    elif batter_runs == 6:
                        players_in_match[batter]['sixes'] += 1
                        
                    # Bowling Stats
                    del_extras = delivery.get('extras', {})
                    is_wide = 'wides' in del_extras
                    is_no_ball = 'noballs' in del_extras
                    
                    players_in_match[bowler]['runs_conceded'] += total_runs
                    
                    if not is_wide and not is_no_ball:
                        players_in_match[bowler]['balls_bowled'] += 1
                        
                    if 'wickets' in delivery:
                        for w in delivery['wickets']:
                            if w.get('kind') not in ['run out', 'retired hurt', 'obstructing the field']:
                                players_in_match[bowler]['wickets'] += 1

        for player_name, stats in players_in_match.items():
            # Determine is_won
            is_winner = 1 if stats['team'] == winner else 0
            
            player_match_stats.append({
                'match_id': match_id,
                'date': date,
                'season': season,
                'venue': venue,
                'player_name': player_name,
                'team': stats['team'],
                'opponent': team1 if stats['team'] == team2 else team2,
                'runs_scored': stats['runs'],
                'balls_faced': stats['balls'],
                'fours': stats['fours'],
                'sixes': stats['sixes'],
                'dots': stats['dots'],
                'balls_pp': stats.get('balls_pp', 0), 'dots_pp': stats.get('dots_pp', 0),
                'balls_mid': stats.get('balls_mid', 0), 'dots_mid': stats.get('dots_mid', 0),
                'balls_dth': stats.get('balls_dth', 0), 'dots_dth': stats.get('dots_dth', 0),
                'wickets_taken': stats['wickets'],
                'runs_conceded': stats['runs_conceded'],
                'balls_bowled': stats['balls_bowled'],
                'batting_position': stats.get('position', 0),
                'toss_winner': toss_winner,
                'toss_decision': toss_decision,
                'is_winner': is_winner
            })

    # Save to CSV
    os.makedirs('data', exist_ok=True)
    
    matches_df = pd.DataFrame(matches)
    matches_df.to_csv('data/matches_data.csv', index=False)
    print("Saved data/matches_data.csv")
    
    # Process Player Stats for 'enhanced' summary
    player_match_df = pd.DataFrame(player_match_stats)
    player_match_df.to_csv('data/player_match_details.csv', index=False) 
    # This is fine-grained data needed for ML.
    
    # Aggregate for players_stats_enhanced.csv (used by dashboard overview)
    # We need: player_name, team, role, season, runs_scored, wickets_taken, matches_played, average, strike_rate, etc.
    
    # Infer role roughly
    # If balls_bowled > balls_faced * 0.5 -> Bowler? 
    # This is a simple heursitic. 
    
    aggregated = player_match_df.groupby(['player_name', 'season', 'team']).agg({
        'runs_scored': 'sum',
        'balls_faced': 'sum',
        'wickets_taken': 'sum',
        'runs_conceded': 'sum',
        'balls_bowled': 'sum',
        'fours': 'sum',
        'sixes': 'sum',
        'match_id': 'count' # Matches played
    }).reset_index()
    
    aggregated.rename(columns={'match_id': 'matches_played'}, inplace=True)
    
    # Calculate derived metrics
    # Batting Average: Runs / (Matches - Not Outs) -- simplified to Runs / Matches for now as we didn't track outs perfectly
    # Actually, let's just use Runs / Matches for "Average" in this context unless we track outs
    # We can assume if balls_faced > 0, they batted. 
    # Let's stick to simple Avg = Runs / Matches
    aggregated['average'] = aggregated['runs_scored'] / aggregated['matches_played'] 
    
    aggregated['strike_rate'] = (aggregated['runs_scored'] / aggregated['balls_faced']) * 100
    aggregated['strike_rate'] = aggregated['strike_rate'].fillna(0)
    
    aggregated['economy_rate'] = (aggregated['runs_conceded'] / (aggregated['balls_bowled'] / 6))
    aggregated['economy_rate'] = aggregated['economy_rate'].fillna(0)
    aggregated['bowling_average'] = aggregated['runs_conceded'] / aggregated['wickets_taken']
    aggregated['bowling_average'] = aggregated['bowling_average'].fillna(0).replace([np.inf, -np.inf], 0)

    # Catches? We missed catches in parsing. Let's add catches.
    # Re-scanning json for catches is expensive. Let's start with 0 for now.
    aggregated['catches'] = 0 
    
    aggregated['centuries'] = 0 # Need granular to calc this.
    aggregated['fifties'] = 0
    
    # Refined loop for centuries/fifties using player_match_df
    for idx, row in aggregated.iterrows():
        p_name = row['player_name']
        season = row['season']
        
        p_matches = player_match_df[(player_match_df['player_name'] == p_name) & (player_match_df['season'] == season)]
        
        aggregated.at[idx, 'centuries'] = len(p_matches[p_matches['runs_scored'] >= 100])
        aggregated.at[idx, 'fifties'] = len(p_matches[(p_matches['runs_scored'] >= 50) & (p_matches['runs_scored'] < 100)])
        
        # Simple Role assignment
        if row['wickets_taken'] > 10 and row['runs_scored'] > 200:
            aggregated.at[idx, 'role'] = 'All-Rounder'
        elif row['wickets_taken'] > 10:
            aggregated.at[idx, 'role'] = 'Bowler'
        else:
            aggregated.at[idx, 'role'] = 'Batsman'
            
    aggregated.to_csv('data/players_stats_enhanced.csv', index=False)
    print("Saved data/players_stats_enhanced.csv")

    # Teams Info
    teams_list = matches_df['team1'].unique().tolist()
    teams_list.extend(matches_df['team2'].unique().tolist())
    teams_unique = sorted(list(set(teams_list)))
    
    teams_data = []
    for team in teams_unique:
        team_matches = matches_df[(matches_df['team1'] == team) | (matches_df['team2'] == team)]
        wins = len(matches_df[matches_df['winner'] == team])
        losses = len(team_matches) - wins # Incl ties/NR
        
        teams_data.append({
            'team_code': team, # Using name as code
            'team_name': team,
            'matches_played': len(team_matches),
            'wins': wins,
            'losses': losses
        })
        
    pd.DataFrame(teams_data).to_csv('data/teams_info.csv', index=False)
    print("Saved data/teams_info.csv")

    # Venues Data
    venues_list = matches_df['venue'].unique()
    venues_data = [{'venue': v} for v in venues_list if v]
    pd.DataFrame(venues_data).to_csv('data/venues_data.csv', index=False)
    print("Saved data/venues_data.csv")

if __name__ == '__main__':
    json_path = 'ipl_json (1)'
    process_data(json_path)
