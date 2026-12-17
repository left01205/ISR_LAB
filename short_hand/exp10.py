# pip install pygame
import random
import pygame
W, H = 800, 500
pygame.init()
screen = pygame.display.set_mode((W, H))
clock = pygame.time.Clock()
font = pygame.font.SysFont(None, 40)
V = pygame.math.Vector2
def kickoff():
    reds = [V(250, 180), V(150, 320)]
    blues = [V(550, 320), V(650, 180)]
    return reds, blues, V(W/2, H/2), V(0, random.uniform(-2, 2))
reds, blues, ball, vel = kickoff()
score = [0, 0]
def play(team, goal):
    chaser = min(team, key=ball.distance_to)
    aim = (goal - ball).normalize()
    for p in team:
        if p is chaser:                  # attacker: get behind, then push
            behind = ball - aim*22
            target = ball if p.distance_to(behind) < 12 else behind
        else:                            # defender: cover own goal side
            own = V(W - goal.x, H/2)
            target = own.lerp(ball, 0.35)
        step = target - p
        if step.length() > 1:
            p += step.normalize() * min(3, step.length())
        if p.distance_to(ball) < 22:     # kick
            noise = V(random.uniform(-.2, .2), random.uniform(-.2, .2))
            vel.update((aim + noise) * 7)


running = True
while running:
    running = not any(e.type == pygame.QUIT for e in pygame.event.get())
    turns = [(reds, V(W, H/2)), (blues, V(0, H/2))]
    random.shuffle(turns)                # no team always kicks last
    for team, goal in turns:
        play(team, goal)
    ball += vel
    vel *= 0.98                          # friction
    if ball.y < 10 or ball.y > H-10:
        vel.y *= -1
        ball.y = max(10, min(H-10, ball.y))
    if ball.x < 10 or ball.x > W-10:
        if 180 < ball.y < 320:           # goal
            score[0 if ball.x > W/2 else 1] += 1
            reds, blues, ball, vel = kickoff()
        else:
          vel.x*=-1
           ball.x = max(10, min(W-10, ball.x))
    screen.fill((30, 120, 50))
    pygame.draw.line(screen, "white", (W/2, 0), (W/2, H), 2)
    for x in (0, W-8):
        pygame.draw.rect(screen, "white", (x, 180, 8, 140))
    for team, colour in ((reds, "red"), (blues, "blue")):
        for p in team:
            pygame.draw.circle(screen, colour, p, 14)
    pygame.draw.circle(screen, "white", ball, 8)
    screen.blit(font.render(f"{score[0]} - {score[1]}", True, "white"),
                (W/2-30, 15))
    pygame.display.flip()
    clock.tick(60)
pygame.quit()
          


