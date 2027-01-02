We want you to create an `annotator-lite-v2`. You should create a specification map which we can implement step by step.

# Brief

We want to create a simple website that allows a user to annotate audio files effienctly.


# Requirements

- There will be no authentication required
- The user will see the home page with a title, a date selector and a dropdown for the files under that date
- Below that the user will see a spectrogram
- Below the spectrogram they will see two buttons side by side, one for activity and one for no_activity.
- Below that they will see a button to go to the next or previous clip.
- The user can play/listen to the audio file by tapping on the spectrogram or when they have selected a label and it automatically.
- The clips will be 10 seconds long.
- The clips should have automatic volume leveling so that the user can listen at a constant volume level regardless if there's faint or loud sounds.
- With the automatic switching to new audio clips, there should be a 500ms delay before playing the next audio clip.


# Implementation Rules

To implement this project you need to follow an incrementatl approach by executing one step and then defining the next narrow step to bring your closer to the goal.

For example, you should first create the project using the vitejs CLI, then install ShadCnUI using the npx command, then understand how you're going to layout the project.

We expect a page component representing the primary page shell and then the heading/title will just be standard shadcn/tailwind html. The spectrogram will be it's own component where it's supplied with STFT data as props and a callback for when it's tapped. This callback can be used to trigger the audio playing.

The buttons can be shadcn buttons in the page component and doens't have to be separate files.

In terms of the data for the page, we need to supply it using RESTful API endpoints. You should use the `docs/annotator-lite/specifications/api_reference.md` as your API specification.

In terms of UI components, you should only use the standard ShadCN UI components with little to no customizations. If you need customization, you should always use tailwindcss. We don't want any stylesheet.

You need to act as an technical architect and plan out the entire project step by step.

# User Journey



# Deployment and Data

We want to deploy this project using Docker and Docker Compose which will run on a Digital Ocean droplet. It's very important that we want export the mongodb data and not lose it. You should prepare the Docker and Docker compose setup in the project. We'll use traefik with lets encrypt SSL cerificate. I'll ensure that we have a domain name pointed at the droplet.

