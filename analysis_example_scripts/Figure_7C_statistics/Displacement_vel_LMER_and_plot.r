install.packages('lmerTest')
install.packages('lme4')
install.packages('nlme')
install.packages('ggplot2')
library(lme4)
library(lmerTest)
library(nlme)
library(ggplot2)
library(dplyr)
library(MuMIn)


setwd("~/Library/CloudStorage/Box-Box/Patek lab/trap_jaw_ant_projects/O.brunneus_3D_Imaging")
my_data <- read.csv('displacement_velocity_data.csv')

#preparing variables/data types
my_data$peak_displacement_um <- as.numeric(my_data$peak_displacement_um)
my_data$peak_velocity_m_per_s <- as.numeric(my_data$peak_velocity_m_per_s)
my_data$specimen_number <- as.factor(my_data$specimen_number)



# Linear model
model <- lmer(peak_velocity_m_per_s ~ peak_displacement_um + (1 |specimen_number), data = my_data, REML= FALSE)
# R2 values
r2_vals <- r.squaredGLMM(model)
r2_marginal <- round(r2_vals[1, "R2m"], 2)
r2_conditional <- round(r2_vals[1, "R2c"], 2)

# pull intercept and slope directly from fixed effects
intercept <- fixef(model)["(Intercept)"]
slope <- fixef(model)["peak_displacement_um"]

# Individual means + number of strikes
indiv_means <- my_data %>%
  group_by(specimen_number) %>%
  summarise(
    mean_displacement = mean(peak_displacement_um, na.rm = TRUE),
    mean_velocity = mean(peak_velocity_m_per_s, na.rm = TRUE),
    n_strikes = sum(!is.na(peak_displacement_um) & !is.na(peak_velocity_m_per_s)),
    .groups = "drop"
  )

# Plot
{ggplot(my_data, aes(
  x = peak_displacement_um,
  y = peak_velocity_m_per_s,
  color = specimen_number
)) +
  
  # Raw points
  geom_point(size = 0.5, alpha = 1.0) +
  
  # Mean circles sized by number of strikes
  geom_point(
    data = indiv_means,
    aes(
      x = mean_displacement,
      y = mean_velocity,
      color = specimen_number,
      fill = specimen_number,
      size = n_strikes
    ),
    shape = 21,
    alpha = 0.5,
    stroke = 1
  ) +
  
  # Mixed model fixed-effect line pulled directly from model
  geom_abline(
    intercept = intercept,
    slope = slope,
    color = "black",
    linewidth = 1.2
  ) +
  
  scale_size_continuous(
    name = "Number of strikes",
    range = c(3, 10)
  ) +
  
  labs(
    x = "Peak displacement (µm)",
    y = expression(paste("Peak velocity (", 10^-1, " m s"^-1, ")")),
    color = "Specimen"
  ) +
  
  guides(fill = "none") +
  
  theme_classic(base_size = 14) +
  #theme(
    #legend.position = "right"
  #) +
  
  annotate(
    "text",
    x = max(my_data$peak_displacement_um, na.rm = TRUE) * 0.15,
    y = max(my_data$peak_velocity_m_per_s, na.rm = TRUE) * 0.95,
    label = paste0(
      "y = ",
      round(intercept, 2),
      " + ",
      round(slope, 2),
      "x\n",
      "Marginal R² = ", r2_marginal, "\n",
      "Conditional R² = ", r2_conditional
    ),
    hjust = 0,
    size = 5,
    color = "black"
  )
  }
ggsave("displacement.pdf", height = 5, width = 11.5)
